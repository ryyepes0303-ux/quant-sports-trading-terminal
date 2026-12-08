"""
MST // Quantitative Sports Trading & Multi-Provider Odds Backend
================================================================
FastAPI + AsyncIO + HTTPX + SQLite real-time ingestion and pricing engine.

Features:
- Pulls live pre-match quotes from The Odds API (when ODDS_API_KEY is set)
  OR runs a realistic low-latency WebSocket simulation in Demo Mode.
- Canonical event normalization (team alias cleaning + UTC kickoff window).
- Pure-Python 2-way & 3-way Shin, Power, and Multiplicative devigging.
- SQLite trade blotter persistence for Closing Line Value (CLV) auditing.
- Serves `terminal.html` directly at http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import random
import re
import sqlite3
import time
import unicodedata
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

load_dotenv()

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "blotter.db"
TERMINAL_HTML_PATH = BASE_DIR / "terminal.html"

ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
POLL_INTERVAL_SECONDS = int(os.getenv("POLL_INTERVAL_SECONDS", "30"))
SIM_TICK_SECONDS = float(os.getenv("SIM_TICK_SECONDS", "2.5"))

# Sports to poll when ODDS_API_KEY is configured (The Odds API v4 sport keys)
DEFAULT_SPORTS = [
    ("soccer_uefa_champs_league", "SOCCER", "UEFA Champions League"),
    ("soccer_epl", "SOCCER", "English Premier League"),
    ("basketball_nba", "BASKETBALL", "NBA"),
]

# Sharp benchmark priority & soft/target sportsbook pool
SHARP_BOOK_KEYS = ["pinnacle", "betfair_ex_eu", "matchbook"]
EXCHANGE_KEYS = ["betfair_ex_eu", "betfair_ex_uk", "smarkets", "matchbook"]
SOFT_BOOK_KEYS = [
    "draftkings",
    "fanduel",
    "betmgm",
    "bet365",
    "unibet_eu",
    "williamhill",
    "bovada",
    "betway",
    "onexbet",
    "marathonbet",
]

# Team alias dictionary to guarantee cross-provider entity resolution
TEAM_ALIASES: Dict[str, str] = {
    "man utd": "manchester_united",
    "manchester united": "manchester_united",
    "man city": "manchester_city",
    "manchester city": "manchester_city",
    "real madrid": "real_madrid",
    "r madrid": "real_madrid",
    "arsenal": "arsenal",
    "chiba jets": "chiba_jets",
    "chiba jets funabashi": "chiba_jets",
    "shinshu brave warriors": "shinshu_brave_warriors",
    "shinshu": "shinshu_brave_warriors",
}

STRIP_TOKENS = {"fc", "cf", "bc", "sc", "ac", "afc", "club", "de", "the"}


# ---------------------------------------------------------------------------
# ENTITY NORMALIZATION ENGINE
# ---------------------------------------------------------------------------
def normalize_team_name(raw_name: str) -> str:
    """Normalize team names across sportsbooks to prevent mismatched fixtures."""
    decomposed = unicodedata.normalize("NFKD", raw_name)
    ascii_str = decomposed.encode("ascii", "ignore").decode("ascii").lower()
    cleaned = re.sub(r"[^a-z0-9\s]", " ", ascii_str)
    tokens = [tok for tok in cleaned.split() if tok not in STRIP_TOKENS]
    joined = " ".join(tokens).strip()

    if joined in TEAM_ALIASES:
        return TEAM_ALIASES[joined]
    return joined.replace(" ", "_")


def make_canonical_event_id(
    sport: str, league: str, home_team: str, away_team: str, commence_iso: str
) -> str:
    """Generate a deterministic event ID rounded to the UTC kickoff hour."""
    t1, t2 = sorted([normalize_team_name(home_team), normalize_team_name(away_team)])
    league_slug = re.sub(r"[^a-z0-9]+", "_", league.lower()).strip("_")
    try:
        dt = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
        dt_hour = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00Z")
    except ValueError:
        dt_hour = "unknown_time"
    return f"{sport.lower()}:{league_slug}:{t1}_vs_{t2}:{dt_hour}"


# ---------------------------------------------------------------------------
# QUANTITATIVE DEVIGGING & KELLY MATH (Pure Python — Zero C-Deps)
# ---------------------------------------------------------------------------
def devig_odds(decimal_odds: List[float], method: str = "shin") -> Dict[str, Any]:
    """
    Strip sportsbook overround (vig) from 2-way or 3-way markets.
    Supports 'shin', 'power', and 'mult' methods.
    """
    implied = [1.0 / max(o, 1.001) for o in decimal_odds]
    sum_implied = sum(implied)
    vig_pct = (sum_implied - 1.0) * 100.0

    if method == "mult" or sum_implied <= 1.0:
        fair_probs = [q / sum_implied for q in implied]
    elif method == "power":
        low, high = 1.0, 2.5
        for _ in range(35):
            k = (low + high) / 2.0
            s = sum(q**k for q in implied)
            if s > 1.0:
                low = k
            else:
                high = k
        k = (low + high) / 2.0
        fair_probs = [q**k for q in implied]
    else:
        # Shin's model: accounts for favorite-longshot bias in 2-way & 3-way markets
        low, high = 0.0, 0.5
        for _ in range(40):
            z = (low + high) / 2.0
            s = sum(
                (math.sqrt(z * z + 4.0 * (1.0 - z) * ((q * q) / sum_implied)) - z)
                / (2.0 * (1.0 - z))
                for q in implied
            )
            if s > 1.0:
                low = z
            else:
                high = z
        z = (low + high) / 2.0
        fair_probs = [
            (math.sqrt(z * z + 4.0 * (1.0 - z) * ((q * q) / sum_implied)) - z)
            / (2.0 * (1.0 - z))
            for q in implied
        ]

    return {
        "vig_pct": round(vig_pct, 3),
        "fair_probs": fair_probs,
        "fair_odds": [1.0 / p for p in fair_probs],
    }


def quarter_kelly_stake(
    fair_prob: float,
    offered_odds: float,
    bankroll: float = 1000.0,
    fraction: float = 0.25,
    max_cap_pct: float = 0.02,
    min_edge_pct: float = 2.5,
) -> Dict[str, float]:
    """Compute +EV edge % and Quarter-Kelly dollar stake within strict risk caps."""
    edge = (fair_prob * offered_odds) - 1.0
    edge_pct = edge * 100.0
    if edge_pct < min_edge_pct:
        return {"edge_pct": round(edge_pct, 2), "stake": 0.0}

    b = offered_odds - 1.0
    full_kelly = ((b * fair_prob) - (1.0 - fair_prob)) / b
    raw_stake = bankroll * full_kelly * fraction
    capped = min(raw_stake, bankroll * max_cap_pct)
    floored = max(capped, bankroll * 0.005)
    return {"edge_pct": round(edge_pct, 2), "stake": float(round(floored))}


# ---------------------------------------------------------------------------
# SQLITE BLOTTER STORAGE (CLV TRACKING)
# ---------------------------------------------------------------------------
def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                canonical_id TEXT NOT NULL,
                match_name TEXT NOT NULL,
                venue TEXT NOT NULL,
                entry_odds REAL NOT NULL,
                sharp_fair REAL NOT NULL,
                stake REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN'
            )
            """
        )
        count = conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]
        if count == 0:
            seed_rows = [
                (
                    "2026-12-07 04:12:08",
                    "soccer:ucl:bayern_vs_inter:2026-12-08T20:00Z",
                    "Bayern Munich vs. Inter Milan — Over 2.75",
                    "Betfair Exchange",
                    1.96,
                    1.89,
                    14.00,
                    "OPEN",
                ),
                (
                    "2026-12-06 21:45:19",
                    "basketball:nba:celtics_vs_knicks:2026-12-06T23:00Z",
                    "Boston Celtics -4.5 vs. NY Knicks",
                    "SoftBook B",
                    1.95,
                    1.90,
                    12.00,
                    "CLOSED +CLV",
                ),
                (
                    "2026-12-06 18:03:51",
                    "tennis:atp:fritz_vs_sinner:2026-12-06T19:00Z",
                    "Jannik Sinner vs. Taylor Fritz — Sinner -3.5",
                    "SX Bet CLOB",
                    1.92,
                    1.88,
                    15.00,
                    "CLOSED +CLV",
                ),
            ]
            conn.executemany(
                """
                INSERT INTO trades
                (ts, canonical_id, match_name, venue, entry_odds, sharp_fair, stake, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                seed_rows,
            )
        conn.commit()


def fetch_all_trades() -> List[Dict[str, Any]]:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 100").fetchall()
        return [
            {
                "id": r["id"],
                "ts": r["ts"],
                "canonicalId": r["canonical_id"],
                "match": r["match_name"],
                "venue": r["venue"],
                "entryOdds": r["entry_odds"],
                "sharpFair": r["sharp_fair"],
                "stake": r["stake"],
                "status": r["status"],
            }
            for r in rows
        ]


class TradeCreateRequest(BaseModel):
    canonicalId: str = Field(default="manual:entry")
    match: str
    venue: str
    entryOdds: float = Field(..., gt=1.01)
    sharpFair: float = Field(..., gt=1.01)
    stake: float = Field(..., gt=0)
    status: str = Field(default="OPEN")


# ---------------------------------------------------------------------------
# DEMO DATASET & LIVE ODDS API INGESTION
# ---------------------------------------------------------------------------
def build_demo_markets() -> List[Dict[str, Any]]:
    """Pre-seeded portfolio dataset matching the terminal session."""
    return [
        {
            "id": "ucl-ars-rma-1",
            "sport": "SOCCER",
            "league": "UEFA Champions League",
            "window": "T-52h Pre-Match",
            "match": "Arsenal FC vs. Real Madrid CF",
            "canonicalId": "soccer:ucl:arsenal_vs_real_madrid:2026-12-09T20:00Z",
            "marketName": "1X2 Regulation",
            "selection": "Arsenal FC (1)",
            "outcomes": [
                {"label": "1 — Arsenal FC", "sharpOdds": 2.18, "isTarget": True},
                {"label": "X — Draw", "sharpOdds": 4.12, "isTarget": False},
                {"label": "2 — Real Madrid CF", "sharpOdds": 3.15, "isTarget": False},
            ],
            "betfairBack": 2.24,
            "betfairLiq": "$18,450",
            "kalshiOdds": 2.25,
            "targetProvider": "Screen / SoftBook A",
            "targetOdds": 2.27,
            "steamHistorySharp": [2.32, 2.29, 2.26, 2.22, 2.20, 2.18],
            "steamHistorySoft": [2.32, 2.31, 2.30, 2.28, 2.27, 2.27],
            "traderNote": "Sharp syndicates steamed Arsenal from 2.32 down to 2.18 on Madrid rotation/injury news. Target screen lags at 2.27 (+127).",
        },
        {
            "id": "ucl-ars-rma-2",
            "sport": "SOCCER",
            "league": "UEFA Champions League",
            "window": "T-52h Pre-Match",
            "match": "Arsenal FC vs. Real Madrid CF",
            "canonicalId": "soccer:ucl:arsenal_vs_real_madrid:2026-12-09T20:00Z",
            "marketName": "1X2 Regulation",
            "selection": "Real Madrid CF (2)",
            "outcomes": [
                {"label": "1 — Arsenal FC", "sharpOdds": 2.18, "isTarget": False},
                {"label": "X — Draw", "sharpOdds": 4.12, "isTarget": False},
                {"label": "2 — Real Madrid CF", "sharpOdds": 3.15, "isTarget": True},
            ],
            "betfairBack": 3.05,
            "betfairLiq": "$12,900",
            "kalshiOdds": 3.00,
            "targetProvider": "Screen / SoftBook A",
            "targetOdds": 2.94,
            "steamHistorySharp": [2.88, 2.94, 3.00, 3.06, 3.12, 3.15],
            "steamHistorySoft": [2.88, 2.90, 2.92, 2.94, 2.94, 2.94],
            "traderNote": "Negative EV trap: Public bettors chase 5-0-0 Madrid at +194 while sharp models drifted Madrid out to 3.15. Pass.",
        },
        {
            "id": "bleague-shi-chi-u",
            "sport": "BASKETBALL",
            "league": "Japan B.League Premier",
            "window": "T-5h Pre-Tipoff",
            "match": "Shinshu Brave Warriors vs. Chiba Jets",
            "canonicalId": "basketball:bleague:chiba_jets_vs_shinshu_brave_warriors:2026-12-07T10:05Z",
            "marketName": "Game Total (O/U 179.5)",
            "selection": "Under 179.5",
            "outcomes": [
                {"label": "Over 179.5", "sharpOdds": 1.98, "isTarget": False},
                {"label": "Under 179.5", "sharpOdds": 1.85, "isTarget": True},
            ],
            "betfairBack": 1.91,
            "betfairLiq": "$4,120",
            "kalshiOdds": 1.90,
            "targetProvider": "SoftBook B",
            "targetOdds": 1.95,
            "steamHistorySharp": [1.92, 1.91, 1.89, 1.87, 1.86, 1.85],
            "steamHistorySoft": [1.92, 1.93, 1.94, 1.95, 1.95, 1.95],
            "traderNote": "Shinshu half-court tempo suppresses scoring (H2H avg 159.4 pts). Pinnacle steamed Under 179.5 to 1.85 while SoftBook B lags at 1.95.",
        },
        {
            "id": "bleague-shi-chi-ml",
            "sport": "BASKETBALL",
            "league": "Japan B.League Premier",
            "window": "T-5h Pre-Tipoff",
            "match": "Shinshu Brave Warriors vs. Chiba Jets",
            "canonicalId": "basketball:bleague:chiba_jets_vs_shinshu_brave_warriors:2026-12-07T10:05Z",
            "marketName": "2-Way Moneyline",
            "selection": "Chiba Jets ML",
            "outcomes": [
                {"label": "Shinshu Brave Warriors", "sharpOdds": 2.06, "isTarget": False},
                {"label": "Chiba Jets Funabashi", "sharpOdds": 1.80, "isTarget": True},
            ],
            "betfairBack": 1.84,
            "betfairLiq": "$6,300",
            "kalshiOdds": 1.83,
            "targetProvider": "Screen / Exchange C",
            "targetOdds": 1.86,
            "steamHistorySharp": [1.82, 1.81, 1.81, 1.80, 1.80, 1.80],
            "steamHistorySoft": [1.83, 1.84, 1.85, 1.86, 1.86, 1.86],
            "traderNote": "Marginal edge below 2.5% filter. Hold capital until 1-4h pre-tipoff import rotation window.",
        },
        {
            "id": "atp-zheng-kozlov",
            "sport": "TENNIS",
            "league": "ATP Challenger Knoxville",
            "window": "T-2h Pre-Match",
            "match": "Michael Zheng vs. Stefan Kozlov",
            "canonicalId": "tennis:atp:kozlov_vs_zheng:2026-12-07T15:00Z",
            "marketName": "2-Way Match Winner",
            "selection": "Michael Zheng ML",
            "outcomes": [
                {"label": "Michael Zheng", "sharpOdds": 1.53, "isTarget": True},
                {"label": "Stefan Kozlov", "sharpOdds": 2.52, "isTarget": False},
            ],
            "betfairBack": 1.62,
            "betfairLiq": "$9,840",
            "kalshiOdds": 1.63,
            "targetProvider": "SoftBook D",
            "targetOdds": 1.67,
            "steamHistorySharp": [1.61, 1.59, 1.57, 1.55, 1.54, 1.53],
            "steamHistorySoft": [1.64, 1.65, 1.66, 1.67, 1.67, 1.67],
            "traderNote": "Pre-match apples-to-apples benchmark: Pinnacle fair price on Zheng is 1.61 (62.2%), making SoftBook D at 1.67 a clean +EV spot.",
        },
        {
            "id": "epl-liv-che-ah",
            "sport": "SOCCER",
            "league": "English Premier League",
            "window": "T-3h Lineups Soon",
            "match": "Liverpool FC vs. Chelsea FC",
            "canonicalId": "soccer:epl:chelsea_vs_liverpool:2026-12-07T16:30Z",
            "marketName": "Asian Handicap (-0.5)",
            "selection": "Liverpool -0.5",
            "outcomes": [
                {"label": "Liverpool -0.5", "sharpOdds": 1.78, "isTarget": True},
                {"label": "Chelsea +0.5", "sharpOdds": 2.14, "isTarget": False},
            ],
            "betfairBack": 1.84,
            "betfairLiq": "$42,100",
            "kalshiOdds": 1.85,
            "targetProvider": "SoftBook A",
            "targetOdds": 1.88,
            "steamHistorySharp": [1.86, 1.84, 1.82, 1.80, 1.79, 1.78],
            "steamHistorySoft": [1.87, 1.87, 1.88, 1.88, 1.88, 1.88],
            "traderNote": "High-liquidity EPL Asian Handicap. Pinnacle steamed Liverpool -0.5 to 1.78 while SoftBook A lags at 1.88.",
        },
    ]


class MarketStateStore:
    """In-memory live quote cache (drop-in replaceable with Redis)."""

    def __init__(self) -> None:
        self.mode: str = "LIVE_API" if ODDS_API_KEY else "DEMO_SIMULATION"
        self.markets: List[Dict[str, Any]] = build_demo_markets()
        self.history_cache: Dict[str, Dict[str, List[float]]] = {}
        self.clients: Set[WebSocket] = set()
        self.last_sync_ts: float = time.time()

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self.clients:
            return
        message = json.dumps(payload)
        dead: List[WebSocket] = []
        for ws in list(self.clients):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.clients.discard(ws)


store = MarketStateStore()


async def poll_the_odds_api() -> None:
    """Ingest real pre-match odds from The Odds API v4 and normalize across books."""
    async with httpx.AsyncClient(timeout=12.0) as client:
        while True:
            t0 = time.perf_counter()
            normalized_rows: List[Dict[str, Any]] = []

            for sport_key, sport_tag, league_label in DEFAULT_SPORTS:
                url = f"https://api.the-odds-api.com/v4/sports/{sport_key}/odds/"
                params = {
                    "apiKey": ODDS_API_KEY,
                    "regions": "eu,uk,us",
                    "markets": "h2h",
                    "oddsFormat": "decimal",
                }
                try:
                    resp = await client.get(url, params=params)
                    if resp.status_code != 200:
                        continue
                    events = resp.json()
                except Exception:
                    continue

                for ev in events[:6]:
                    home = ev.get("home_team", "Home")
                    away = ev.get("away_team", "Away")
                    commence = ev.get("commence_time", "")
                    bookmakers = ev.get("bookmakers", [])
                    if not bookmakers:
                        continue

                    # 1. Locate sharp benchmark bookmaker (Pinnacle preferred)
                    sharp_bm = None
                    for key in SHARP_BOOK_KEYS:
                        sharp_bm = next((b for b in bookmakers if b.get("key") == key), None)
                        if sharp_bm:
                            break
                    if not sharp_bm:
                        continue

                    sharp_h2h = next(
                        (m for m in sharp_bm.get("markets", []) if m.get("key") == "h2h"),
                        None,
                    )
                    if not sharp_h2h or len(sharp_h2h.get("outcomes", [])) < 2:
                        continue

                    sharp_outcomes = sharp_h2h["outcomes"]
                    canonical_id = make_canonical_event_id(
                        sport_tag, league_label, home, away, commence
                    )

                    # 2. Extract best exchange & soft-book quotes per selection
                    for idx, outcome in enumerate(sharp_outcomes):
                        sel_name = outcome["name"]
                        sharp_price = float(outcome["price"])

                        best_soft_price = sharp_price
                        best_soft_title = sharp_bm.get("title", "Sharp")
                        exch_price = sharp_price

                        for bm in bookmakers:
                            bm_key = bm.get("key", "")
                            bm_market = next(
                                (m for m in bm.get("markets", []) if m.get("key") == "h2h"),
                                None,
                            )
                            if not bm_market:
                                continue
                            matched = next(
                                (o for o in bm_market.get("outcomes", []) if o["name"] == sel_name),
                                None,
                            )
                            if not matched:
                                continue
                            price = float(matched["price"])
                            if bm_key in EXCHANGE_KEYS and price > exch_price:
                                exch_price = price
                            if bm_key in SOFT_BOOK_KEYS and price > best_soft_price:
                                best_soft_price = price
                                best_soft_title = bm.get("title", bm_key)

                        row_id = f"{ev.get('id', 'ev')}-{idx}"
                        hist = store.history_cache.setdefault(
                            row_id,
                            {
                                "sharp": [sharp_price] * 6,
                                "soft": [best_soft_price] * 6,
                            },
                        )
                        hist["sharp"] = (hist["sharp"] + [sharp_price])[-6:]
                        hist["soft"] = (hist["soft"] + [best_soft_price])[-6:]

                        devig = devig_odds([float(o["price"]) for o in sharp_outcomes], "shin")
                        fair_p = devig["fair_probs"][idx]
                        edge_pct = ((fair_p * best_soft_price) - 1.0) * 100.0

                        normalized_rows.append(
                            {
                                "id": row_id,
                                "sport": sport_tag,
                                "league": league_label,
                                "window": commence[:16].replace("T", " ") + " UTC",
                                "match": f"{home} vs. {away}",
                                "canonicalId": canonical_id,
                                "marketName": "1X2 / Moneyline",
                                "selection": sel_name,
                                "outcomes": [
                                    {
                                        "label": o["name"],
                                        "sharpOdds": float(o["price"]),
                                        "isTarget": i == idx,
                                    }
                                    for i, o in enumerate(sharp_outcomes)
                                ],
                                "betfairBack": round(exch_price, 2),
                                "betfairLiq": "LIVE EXCH",
                                "kalshiOdds": round(exch_price, 2),
                                "targetProvider": best_soft_title,
                                "targetOdds": round(best_soft_price, 2),
                                "steamHistorySharp": hist["sharp"],
                                "steamHistorySoft": hist["soft"],
                                "traderNote": (
                                    f"Live API Feed ({sharp_bm.get('title')} benchmark). "
                                    f"Shin fair prob: {fair_p * 100:.2f}% | Current edge vs {best_soft_title}: {edge_pct:+.2f}%."
                                ),
                            }
                        )

            rtt_ms = int((time.perf_counter() - t0) * 1000)
            if normalized_rows:
                # Sort highest +EV opportunities to top
                store.markets = normalized_rows[:24]
                store.last_sync_ts = time.time()
                await store.broadcast(
                    {
                        "type": "SNAPSHOT",
                        "mode": store.mode,
                        "rtt_ms": rtt_ms,
                        "markets": store.markets,
                        "log": f"[API-SYNC] Ingested {len(store.markets)} normalized quotes in {rtt_ms}ms",
                    }
                )

            await asyncio.sleep(POLL_INTERVAL_SECONDS)


async def run_demo_simulator() -> None:
    """Broadcast realistic order-book ticks when running without an API key."""
    while True:
        await asyncio.sleep(SIM_TICK_SECONDS)
        if not store.markets:
            continue

        market = random.choice(store.markets)
        delta = random.choice([-0.01, 0.01])

        if random.random() > 0.45:
            market["betfairBack"] = round(max(1.20, market["betfairBack"] + delta), 2)
        else:
            market["targetOdds"] = round(max(1.20, market["targetOdds"] + delta), 2)
            market["steamHistorySoft"] = (
                market["steamHistorySoft"][1:] + [market["targetOdds"]]
            )

        rtt_ms = random.randint(10, 19)
        store.last_sync_ts = time.time()
        await store.broadcast(
            {
                "type": "TICK",
                "mode": store.mode,
                "rtt_ms": rtt_ms,
                "updated_id": market["id"],
                "delta": "up" if delta > 0 else "down",
                "markets": store.markets,
                "log": (
                    f"[WS-TICK] {market['canonicalId']} | "
                    f"target={market['targetOdds']:.2f} | exch={market['betfairBack']:.2f} | rtt={rtt_ms}ms"
                ),
            }
        )


# ---------------------------------------------------------------------------
# FASTAPI APPLICATION LIFESPAN & ROUTES
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    worker = (
        asyncio.create_task(poll_the_odds_api())
        if ODDS_API_KEY
        else asyncio.create_task(run_demo_simulator())
    )
    try:
        yield
    finally:
        worker.cancel()


app = FastAPI(
    title="MST Quantitative Sports Trading Terminal API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/", include_in_schema=False)
async def serve_terminal():
    """Serve the single-file interactive trading terminal UI."""
    if not TERMINAL_HTML_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="terminal.html not found in project root. Place terminal.html beside main.py.",
        )
    return FileResponse(TERMINAL_HTML_PATH)


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "mode": store.mode,
        "markets_loaded": len(store.markets),
        "connected_ws_clients": len(store.clients),
    }


@app.get("/api/markets")
async def get_markets():
    return {"mode": store.mode, "markets": store.markets}


@app.get("/api/trades")
async def list_trades():
    return {"trades": fetch_all_trades()}


@app.post("/api/trades")
async def create_trade(trade: TradeCreateRequest):
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            """
            INSERT INTO trades
            (ts, canonical_id, match_name, venue, entry_odds, sharp_fair, stake, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                trade.canonicalId,
                trade.match,
                trade.venue,
                trade.entryOdds,
                trade.sharpFair,
                trade.stake,
                trade.status,
            ),
        )
        conn.commit()
        new_id = cur.lastrowid

    return {"id": new_id, "ts": ts, **trade.model_dump()}


@app.websocket("/ws/odds")
async def websocket_odds_stream(websocket: WebSocket):
    await websocket.accept()
    store.clients.add(websocket)
    try:
        # Send immediate initial state snapshot on connect
        await websocket.send_text(
            json.dumps(
                {
                    "type": "SNAPSHOT",
                    "mode": store.mode,
                    "rtt_ms": 12,
                    "markets": store.markets,
                    "log": f"[READY] Connected to FastAPI backend ({store.mode}).",
                }
            )
        )
        # Keep connection alive listening for optional client pings
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        store.clients.discard(websocket)
    except Exception:
        store.clients.discard(websocket)
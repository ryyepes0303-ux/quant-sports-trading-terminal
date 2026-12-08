"""
Master Sport Trading (MST) // Quantitative Odds Terminal Backend (v2.0)
-----------------------------------------------------------------------
Features:
- Rock-solid FastAPI + AsyncIO WebSocket bridge (/ws/quotes) with live RTT ping/pong
- CORS-enabled for seamless localhost & file:// fallback connections
- Credit-safe Manual Sync controller (POST /api/sync) for The Odds API (reads x-requests-remaining)
- Pure-Python Shin, Power, and Multiplicative devigging (2-way & 3-way 1X2 markets)
- Canonical event normalization + live ingestion stream logs
- SQLite persistent CLV & Trade Blotter (blotter.db)

Run locally:
    uvicorn main:app --reload
Open:
    http://127.0.0.1:8000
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
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "blotter.db"
ODDS_API_BASE = "https://api.the-odds-api.com/v4"

# Sharp books in priority order (eu region on The Odds API includes pinnacle & betfair_ex_eu for 1 credit)
SHARP_BOOK_PRIORITY = ["pinnacle", "betfair_ex_eu", "betfair_ex_uk", "matchbook", "marathonbet"]
EXCHANGE_BOOK_KEYS = {"betfair_ex_eu", "betfair_ex_uk", "betfair", "matchbook", "smarkets"}

SUPPORTED_SPORTS = {
    "upcoming": {"label": "Upcoming (All Sports • 1 Credit)", "category": "ALL"},
    "soccer_uefa_champs_league": {"label": "UEFA Champions League (1 Credit)", "category": "SOCCER"},
    "soccer_epl": {"label": "English Premier League (1 Credit)", "category": "SOCCER"},
    "soccer_spain_la_liga": {"label": "La Liga (1 Credit)", "category": "SOCCER"},
    "basketball_nba": {"label": "NBA Basketball (1 Credit)", "category": "BASKETBALL"},
    "basketball_euroleague": {"label": "EuroLeague Basketball (1 Credit)", "category": "BASKETBALL"},
    "tennis_atp_french_open": {"label": "ATP Tennis (1 Credit)", "category": "TENNIS"},
}


# =============================================================================
# 1. PURE-PYTHON DEVIGGING ENGINE (SHIN / POWER / MULTIPLICATIVE)
# =============================================================================

def devig_multiplicative(raw_odds: List[float]) -> List[float]:
    inv = [1.0 / o for o in raw_odds if o > 1.0]
    total = sum(inv)
    if total <= 0:
        return [1.0 / len(raw_odds)] * len(raw_odds)
    return [p / total for p in inv]


def devig_power(raw_odds: List[float]) -> List[float]:
    """Solves sum((1/O_i)^k) = 1 via bisection."""
    inv = [1.0 / o for o in raw_odds if o > 1.0]
    total = sum(inv)
    if total <= 1.00001:
        return [p / total for p in inv]

    lo, hi = 1.0, 20.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        s = sum(p ** mid for p in inv)
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    k = 0.5 * (lo + hi)
    probs = [p ** k for p in inv]
    norm = sum(probs)
    return [p / norm for p in probs]


def devig_shin(raw_odds: List[float]) -> List[float]:
    """
    Shin's (1991/1993) insider-trading devigging model.
    Corrects favorite-longshot bias in 2-way and 3-way (1X2) markets.
    """
    inv = [1.0 / o for o in raw_odds if o > 1.0]
    s = sum(inv)
    if s <= 1.00001:
        return [p / s for p in inv]

    def shin_probs(z: float) -> List[float]:
        out = []
        for q in inv:
            inside = (z ** 2) + 4.0 * (1.0 - z) * ((q ** 2) / s)
            p = (math.sqrt(max(inside, 0.0)) - z) / (2.0 * (1.0 - z))
            out.append(p)
        return out

    lo, hi = 0.0, 0.50
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if sum(shin_probs(mid)) > 1.0:
            lo = mid
        else:
            hi = mid
    probs = shin_probs(0.5 * (lo + hi))
    norm = sum(probs)
    return [p / norm for p in probs]


def compute_devig(raw_odds: List[float], method: str = "shin") -> Tuple[List[float], float]:
    valid = [max(1.01, float(o)) for o in raw_odds]
    vig_pct = (sum(1.0 / o for o in valid) - 1.0) * 100.0
    m = method.lower()
    if m == "power":
        probs = devig_power(valid)
    elif m == "multiplicative":
        probs = devig_multiplicative(valid)
    else:
        probs = devig_shin(valid)
    return probs, round(vig_pct, 2)


# =============================================================================
# 2. CANONICAL EVENT NORMALIZATION
# =============================================================================

TEAM_ALIASES = {
    "arsenal fc": "arsenal",
    "real madrid cf": "real_madrid",
    "liverpool fc": "liverpool",
    "chelsea fc": "chelsea",
    "manchester united fc": "man_utd",
    "manchester city fc": "man_city",
    "shinshu brave warriors": "shinshu_bw",
    "chiba jets funabashi": "chiba_jets",
    "chiba jets": "chiba_jets",
}


def slugify_team(name: str) -> str:
    cleaned = name.lower().strip()
    if cleaned in TEAM_ALIASES:
        return TEAM_ALIASES[cleaned]
    cleaned = re.sub(r"\b(fc|cf|bc|sc|ac|club|de)\b", "", cleaned)
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned or "unknown"


def build_canonical_id(sport: str, league: str, team_a: str, team_b: str, commence_iso: str) -> str:
    a, b = sorted([slugify_team(team_a), slugify_team(team_b)])
    league_slug = re.sub(r"[^a-z0-9]+", "_", league.lower()).strip("_")[:18]
    try:
        dt = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
        dt_hour = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:00Z")
    except Exception:
        dt_hour = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00Z")
    return f"{sport.lower()}:{league_slug}:{a}_vs_{b}:{dt_hour}"


def format_time_to_start(commence_iso: str) -> str:
    try:
        dt = datetime.fromisoformat(commence_iso.replace("Z", "+00:00"))
        diff_sec = (dt - datetime.now(timezone.utc)).total_seconds()
        if diff_sec <= 0:
            return "LIVE / In-Play"
        hours = diff_sec / 3600.0
        if hours < 1:
            return f"T-{int(diff_sec // 60)}m Lineups Out"
        if hours < 6:
            return f"T-{int(round(hours))}h Pre-Kickoff"
        return f"T-{int(round(hours))}h Pre-Match"
    except Exception:
        return "Pre-Match"


# =============================================================================
# 3. SQLITE CLV & TRADE BLOTTER PERSISTENCE
# =============================================================================

def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            canonical_id TEXT NOT NULL,
            match_label TEXT NOT NULL,
            selection TEXT NOT NULL,
            venue TEXT NOT NULL,
            entry_odds REAL NOT NULL,
            sharp_fair_odds REAL NOT NULL,
            closing_fair_odds REAL NOT NULL,
            clv_pct REAL NOT NULL,
            stake REAL NOT NULL,
            est_ev_usd REAL NOT NULL
        )
        """
    )
    cur.execute("SELECT COUNT(*) FROM trades")
    if cur.fetchone()[0] == 0:
        seed_rows = [
            (
                "2026-12-08 18:42 UTC",
                "soccer:ucl:arsenal_vs_real_madrid:2026-12-09T20:00Z",
                "Arsenal FC vs. Real Madrid CF",
                "Arsenal FC (1)",
                "Screen / SoftBook A",
                2.27,
                2.21,
                2.19,
                3.65,
                6.00,
                0.22,
            ),
            (
                "2026-12-08 17:15 UTC",
                "tennis:atp_knoxville:kozlov_vs_zheng:2026-12-08T21:00Z",
                "Michael Zheng vs. Stefan Kozlov",
                "Michael Zheng ML",
                "SoftBook D",
                1.70,
                1.59,
                1.61,
                5.59,
                20.00,
                1.37,
            ),
            (
                "2026-12-07 10:10 UTC",
                "basketball:bleague:chiba_jets_vs_shinshu_bw:2026-12-07T10:00Z",
                "Shinshu Brave Warriors vs. Chiba Jets",
                "Chiba Jets ML",
                "Screen / Exchange C",
                1.91,
                1.87,
                1.92,
                -0.52,
                10.00,
                0.21,
            ),
        ]
        cur.executemany(
            """
            INSERT INTO trades (
                timestamp, canonical_id, match_label, selection, venue,
                entry_odds, sharp_fair_odds, closing_fair_odds, clv_pct, stake, est_ev_usd
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            seed_rows,
        )
    conn.commit()
    conn.close()


def fetch_blotter() -> List[Dict[str, Any]]:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM trades ORDER BY id DESC LIMIT 100").fetchall()
    conn.close()
    return [dict(r) for r in rows]


def insert_trade(trade: Dict[str, Any]) -> Dict[str, Any]:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute(
        """
        INSERT INTO trades (
            timestamp, canonical_id, match_label, selection, venue,
            entry_odds, sharp_fair_odds, closing_fair_odds, clv_pct, stake, est_ev_usd
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            trade["timestamp"],
            trade["canonical_id"],
            trade["match_label"],
            trade["selection"],
            trade["venue"],
            trade["entry_odds"],
            trade["sharp_fair_odds"],
            trade["closing_fair_odds"],
            trade["clv_pct"],
            trade["stake"],
            trade["est_ev_usd"],
        ),
    )
    trade_id = cur.lastrowid
    conn.commit()
    conn.close()
    trade["id"] = trade_id
    return trade


def delete_trade(trade_id: int) -> bool:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("DELETE FROM trades WHERE id = ?", (trade_id,))
    deleted = cur.rowcount > 0
    conn.commit()
    conn.close()
    return deleted


# =============================================================================
# 4. STATE MANAGER & DEMO SEED DATA
# =============================================================================

def build_demo_markets() -> List[Dict[str, Any]]:
    """Initial realistic institutional demo matrix matching your research session."""
    return [
        {
            "id": "arsenal-rm-home",
            "canonical_id": "soccer:ucl:arsenal_vs_real_madrid:2026-12-09T20:00Z",
            "sport": "SOCCER",
            "sport_badge": "SOC",
            "league": "UEFA Champions League",
            "timing": "T-25h Pre-Match",
            "match_label": "Arsenal FC vs. Real Madrid CF",
            "market_label": "1X2 Regulation",
            "selection_label": "Arsenal FC (1)",
            "selection_index": 0,
            "outcomes": [
                {"name": "1 — Arsenal FC", "sharp_raw": 2.18},
                {"name": "X — Draw", "sharp_raw": 4.12},
                {"name": "2 — Real Madrid CF", "sharp_raw": 3.15},
            ],
            "betfair_back": 2.29,
            "betfair_liq": "$18,450",
            "clob_odds": 2.25,
            "clob_cents": "44¢",
            "target_odds": 2.28,
            "target_provider": "Screen / SoftBook A",
            "history_fair": [2.32, 2.29, 2.26, 2.24, 2.22, 2.21],
            "history_target": [2.27, 2.27, 2.28, 2.28, 2.27, 2.28],
            "trader_note": "Sharp syndicates steamed Arsenal from 2.32 down to 2.18 on Madrid rotation/injury news. Target screen lags at 2.28 (+128).",
            "source": "DEMO",
        },
        {
            "id": "arsenal-rm-away",
            "canonical_id": "soccer:ucl:arsenal_vs_real_madrid:2026-12-09T20:00Z",
            "sport": "SOCCER",
            "sport_badge": "SOC",
            "league": "UEFA Champions League",
            "timing": "T-25h Pre-Match",
            "match_label": "Arsenal FC vs. Real Madrid CF",
            "market_label": "1X2 Regulation",
            "selection_label": "Real Madrid CF (2)",
            "selection_index": 2,
            "outcomes": [
                {"name": "1 — Arsenal FC", "sharp_raw": 2.18},
                {"name": "X — Draw", "sharp_raw": 4.12},
                {"name": "2 — Real Madrid CF", "sharp_raw": 3.15},
            ],
            "betfair_back": 3.03,
            "betfair_liq": "$12,900",
            "clob_odds": 3.00,
            "clob_cents": "33¢",
            "target_odds": 2.94,
            "target_provider": "Screen / SoftBook A",
            "history_fair": [3.08, 3.11, 3.14, 3.17, 3.19, 3.21],
            "history_target": [2.95, 2.95, 2.94, 2.94, 2.94, 2.94],
            "trader_note": "Negative EV trap: Public money holds Madrid short at +194 (2.94) while sharp fair price drifted out to 3.21.",
            "source": "DEMO",
        },
        {
            "id": "shinshu-chiba-u1795",
            "canonical_id": "basketball:bleague:chiba_jets_vs_shinshu_bw:2026-12-09T10:00Z",
            "sport": "BASKETBALL",
            "sport_badge": "BAS",
            "league": "Japan B.League Premier",
            "timing": "T-5h Pre-Tipoff",
            "match_label": "Shinshu Brave Warriors vs. Chiba Jets",
            "market_label": "Game Total (O/U 179.5)",
            "selection_label": "Under 179.5",
            "selection_index": 0,
            "outcomes": [
                {"name": "Under 179.5", "sharp_raw": 1.85},
                {"name": "Over 179.5", "sharp_raw": 1.98},
            ],
            "betfair_back": 1.85,
            "betfair_liq": "$4,120",
            "clob_odds": 1.90,
            "clob_cents": "53¢",
            "target_odds": 1.95,
            "target_provider": "SoftBook B",
            "history_fair": [1.96, 1.95, 1.95, 1.94, 1.93, 1.93],
            "history_target": [1.94, 1.95, 1.95, 1.95, 1.95, 1.95],
            "trader_note": "Pace clash: Shinshu half-court tempo vs Chiba 189.5 avg total. Edge (+1.0%) sits below 2.5% execution threshold.",
            "source": "DEMO",
        },
        {
            "id": "shinshu-chiba-ml",
            "canonical_id": "basketball:bleague:chiba_jets_vs_shinshu_bw:2026-12-09T10:00Z",
            "sport": "BASKETBALL",
            "sport_badge": "BAS",
            "league": "Japan B.League Premier",
            "timing": "T-5h Pre-Tipoff",
            "match_label": "Shinshu Brave Warriors vs. Chiba Jets",
            "market_label": "2-Way Moneyline",
            "selection_label": "Chiba Jets ML",
            "selection_index": 0,
            "outcomes": [
                {"name": "Chiba Jets ML", "sharp_raw": 1.80},
                {"name": "Shinshu BW ML", "sharp_raw": 2.06},
            ],
            "betfair_back": 1.90,
            "betfair_liq": "$6,300",
            "clob_odds": 1.83,
            "clob_cents": "55¢",
            "target_odds": 1.89,
            "target_provider": "Screen / Exchange C",
            "history_fair": [1.89, 1.88, 1.88, 1.87, 1.87, 1.87],
            "history_target": [1.88, 1.89, 1.89, 1.89, 1.89, 1.89],
            "trader_note": "Tight pick'em pricing despite Chiba's 11-10 record; wait for pre-tipoff import rotation confirmation.",
            "source": "DEMO",
        },
        {
            "id": "zheng-kozlov-ml",
            "canonical_id": "tennis:atp_knoxville:kozlov_vs_zheng:2026-12-09T16:00Z",
            "sport": "TENNIS",
            "sport_badge": "TEN",
            "league": "ATP Challenger Knoxville",
            "timing": "T-2h Pre-Match",
            "match_label": "Michael Zheng vs. Stefan Kozlov",
            "market_label": "2-Way Match Winner",
            "selection_label": "Michael Zheng ML",
            "selection_index": 0,
            "outcomes": [
                {"name": "Michael Zheng ML", "sharp_raw": 1.53},
                {"name": "Stefan Kozlov ML", "sharp_raw": 2.52},
            ],
            "betfair_back": 1.62,
            "betfair_liq": "$9,840",
            "clob_odds": 1.63,
            "clob_cents": "61¢",
            "target_odds": 1.70,
            "target_provider": "SoftBook D",
            "history_fair": [1.65, 1.63, 1.62, 1.61, 1.60, 1.59],
            "history_target": [1.70, 1.70, 1.70, 1.70, 1.70, 1.70],
            "trader_note": "High-conviction pre-match discrepancy: Pinnacle steamed Zheng to 1.53 (fair 1.59) while SoftBook D still offers 1.70.",
            "source": "DEMO",
        },
        {
            "id": "liverpool-chelsea-ah",
            "canonical_id": "soccer:epl:chelsea_vs_liverpool:2026-12-09T19:00Z",
            "sport": "SOCCER",
            "sport_badge": "SOC",
            "league": "English Premier League",
            "timing": "T-3h Lineups Soon",
            "match_label": "Liverpool FC vs. Chelsea FC",
            "market_label": "Asian Handicap (-0.5)",
            "selection_label": "Liverpool -0.5",
            "selection_index": 0,
            "outcomes": [
                {"name": "Liverpool -0.5", "sharp_raw": 1.78},
                {"name": "Chelsea +0.5", "sharp_raw": 2.14},
            ],
            "betfair_back": 1.84,
            "betfair_liq": "$42,100",
            "clob_odds": 1.85,
            "clob_cents": "54¢",
            "target_odds": 1.79,
            "target_provider": "SoftBook A",
            "history_fair": [1.81, 1.82, 1.82, 1.83, 1.83, 1.83],
            "history_target": [1.80, 1.80, 1.79, 1.79, 1.79, 1.79],
            "trader_note": "Sharp money drifting slightly toward Chelsea +0.5 ahead of team sheets. No edge on SoftBook A.",
            "source": "DEMO",
        },
    ]


class TerminalState:
    def __init__(self) -> None:
        self.markets: List[Dict[str, Any]] = build_demo_markets()
        self.logs: List[Dict[str, str]] = []
        self.clients: List[WebSocket] = []
        self.live_ticks_enabled: bool = True
        self.mode: str = "API_READY" if self.has_api_key() else "DEMO_SIM"
        self.last_sync_utc: Optional[str] = None
        self.last_sync_sport: str = "upcoming"
        self.credits_remaining: Optional[int] = None
        self.credits_used: Optional[int] = None
        self.credits_last_cost: Optional[int] = None
        self.add_log(
            "SYS",
            "FastAPI Quant Engine initialized. "
            + (
                "ODDS_API_KEY detected in .env — Auto-poll disabled to protect credits. Click 'SYNC LIVE ODDS' to fetch."
                if self.has_api_key()
                else "No ODDS_API_KEY in .env — running Demo Simulation Mode. Add key to .env for live sync."
            ),
        )

    @staticmethod
    def has_api_key() -> bool:
        key = os.getenv("ODDS_API_KEY", "").strip()
        return bool(key and key != "your_key_here" and key != "paste_your_key_here")

    def add_log(self, tag: str, message: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        self.logs.insert(0, {"ts": ts, "tag": tag, "message": message})
        self.logs = self.logs[:60]

    def build_snapshot_payload(self) -> Dict[str, Any]:
        return {
            "type": "snapshot",
            "server_ts": int(time.time() * 1000),
            "mode": self.mode,
            "has_api_key": self.has_api_key(),
            "live_ticks_enabled": self.live_ticks_enabled,
            "last_sync_utc": self.last_sync_utc,
            "last_sync_sport": self.last_sync_sport,
            "credits": {
                "remaining": self.credits_remaining,
                "used": self.credits_used,
                "last_cost": self.credits_last_cost,
            },
            "sports": SUPPORTED_SPORTS,
            "markets": self.markets,
            "blotter": fetch_blotter(),
            "logs": self.logs[:25],
        }

    async def broadcast(self, payload: Dict[str, Any]) -> None:
        if not self.clients:
            return
        dead: List[WebSocket] = []
        raw = json.dumps(payload)
        for ws in list(self.clients):
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.clients:
                self.clients.remove(ws)

    def step_demo_ticks(self) -> None:
        """Subtle, realistic market micro-moves when live ticks are active on DEMO quotes."""
        if not self.live_ticks_enabled:
            return
        updated = False
        for m in self.markets:
            if m.get("source") != "DEMO":
                continue
            if random.random() < 0.45:
                delta = random.choice([-0.01, 0.01])
                idx = m["selection_index"]
                o = m["outcomes"][idx]["sharp_raw"]
                new_o = round(max(1.15, min(6.50, o + delta)), 2)
                m["outcomes"][idx]["sharp_raw"] = new_o
                # Update fair history
                raw_list = [x["sharp_raw"] for x in m["outcomes"]]
                probs, _ = compute_devig(raw_list, "shin")
                fair = round(1.0 / probs[idx], 2)
                m["history_fair"] = (m["history_fair"][1:] + [fair])[-6:]
                # Occasional laggy target move
                if random.random() < 0.25:
                    t_delta = random.choice([-0.01, 0.0, 0.01])
                    m["target_odds"] = round(max(1.15, m["target_odds"] + t_delta), 2)
                m["history_target"] = (m["history_target"][1:] + [m["target_odds"]])[-6:]
                updated = True
        if updated and random.random() < 0.35:
            m = random.choice(self.markets)
            self.add_log("TICK", f"Normalized tick -> {m['canonical_id']} | Sharp raw={m['outcomes'][m['selection_index']]['sharp_raw']:.2f}")


state = TerminalState()


# =============================================================================
# 5. CREDIT-SAFE THE ODDS API SYNC ENGINE
# =============================================================================

def infer_sport_meta(sport_key: str, sport_title: str) -> Tuple[str, str]:
    sk = sport_key.lower()
    if "soccer" in sk:
        return "SOCCER", "SOC"
    if "basketball" in sk:
        return "BASKETBALL", "BAS"
    if "tennis" in sk:
        return "TENNIS", "TEN"
    return (sport_title.upper()[:10] or "OTHER"), (sport_title.upper()[:3] or "OTH")


def parse_odds_api_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Converts raw The Odds API v4 JSON into normalized Multi-Provider Matrix rows.
    Uses Pinnacle (or highest-priority sharp book) as the No-Vig truth benchmark,
    extracts Betfair Exchange if available, and finds the highest soft-book quote.
    """
    parsed: List[Dict[str, Any]] = []

    for ev in events:
        home = ev.get("home_team", "Home")
        away = ev.get("away_team", "Away")
        sport_key = ev.get("sport_key", "unknown")
        sport_title = ev.get("sport_title", sport_key)
        commence = ev.get("commence_time", "")
        bookmakers = ev.get("bookmakers", [])
        if not bookmakers:
            continue

        sport_cat, sport_badge = infer_sport_meta(sport_key, sport_title)
        canonical_id = build_canonical_id(sport_cat, sport_title, home, away, commence)
        timing = format_time_to_start(commence)

        # Collect h2h prices per bookmaker
        book_h2h: Dict[str, Dict[str, float]] = {}
        book_titles: Dict[str, str] = {}
        for bm in bookmakers:
            bkey = bm.get("key", "")
            btitle = bm.get("title", bkey)
            for mk in bm.get("markets", []):
                if mk.get("key") != "h2h":
                    continue
                outcome_map: Dict[str, float] = {}
                for oc in mk.get("outcomes", []):
                    name = oc.get("name")
                    price = oc.get("price")
                    if name and isinstance(price, (int, float)) and price > 1.01:
                        outcome_map[name] = float(price)
                if len(outcome_map) >= 2:
                    book_h2h[bkey] = outcome_map
                    book_titles[bkey] = btitle

        if len(book_h2h) < 2:
            continue

        # Select sharp benchmark book
        sharp_key: Optional[str] = None
        for candidate in SHARP_BOOK_PRIORITY:
            if candidate in book_h2h:
                sharp_key = candidate
                break

        # Build canonical outcome order: Home, (Draw if 3-way), Away
        sample_outcomes = list(book_h2h[sharp_key].keys()) if sharp_key else list(next(iter(book_h2h.values())).keys())
        ordered_names: List[str] = []
        if home in sample_outcomes:
            ordered_names.append(home)
        if "Draw" in sample_outcomes:
            ordered_names.append("Draw")
        if away in sample_outcomes:
            ordered_names.append(away)
        for n in sample_outcomes:
            if n not in ordered_names:
                ordered_names.append(n)

        if sharp_key:
            sharp_prices = [book_h2h[sharp_key].get(n, 0.0) for n in ordered_names]
            sharp_source_label = book_titles.get(sharp_key, sharp_key)
        else:
            # Market consensus average fallback if Pinnacle not yet posted
            sharp_prices = []
            for n in ordered_names:
                vals = [m[n] for m in book_h2h.values() if n in m]
                sharp_prices.append(round(sum(vals) / len(vals), 2) if vals else 0.0)
            sharp_source_label = "Market Consensus"

        if any(p <= 1.01 for p in sharp_prices):
            continue

        # Extract Betfair Exchange back price if present
        bf_key = next((k for k in ("betfair_ex_eu", "betfair_ex_uk", "betfair") if k in book_h2h), None)

        market_label = "1X2 Regulation" if len(ordered_names) == 3 else "2-Way Moneyline"
        probs_shin, vig_pct = compute_devig(sharp_prices, "shin")

        # For each side (Home & Away — plus Draw if +EV), pick best soft quote and build a row
        best_rows_for_event = []
        for idx, sel_name in enumerate(ordered_names):
            best_price = 0.0
            best_book = ""
            for bkey, omap in book_h2h.items():
                if bkey == sharp_key:
                    continue
                val = omap.get(sel_name, 0.0)
                if val > best_price:
                    best_price = val
                    best_book = book_titles.get(bkey, bkey)

            if best_price <= 1.01:
                continue

            fair_prob = probs_shin[idx]
            fair_odds = round(1.0 / fair_prob, 2)
            edge_pct = ((fair_prob * best_price) - 1.0) * 100.0

            bf_price = book_h2h[bf_key].get(sel_name) if bf_key else None
            clob_est = round(fair_odds, 2)
            clob_cents = f"{int(round(fair_prob * 100))}¢"

            side_tag = sel_name
            if len(ordered_names) == 3:
                if sel_name == home:
                    side_tag = f"{home} (1)"
                elif sel_name == "Draw":
                    side_tag = "Draw (X)"
                elif sel_name == away:
                    side_tag = f"{away} (2)"
            else:
                side_tag = f"{sel_name} ML"

            outcomes_payload = [
                {"name": n, "sharp_raw": round(sharp_prices[i], 2)}
                for i, n in enumerate(ordered_names)
            ]

            row = {
                "id": f"live-{ev.get('id', canonical_id)}-{idx}",
                "canonical_id": canonical_id,
                "sport": sport_cat,
                "sport_badge": sport_badge,
                "league": sport_title,
                "timing": timing,
                "match_label": f"{home} vs. {away}",
                "market_label": market_label,
                "selection_label": side_tag,
                "selection_index": idx,
                "outcomes": outcomes_payload,
                "betfair_back": round(bf_price, 2) if bf_price else None,
                "betfair_liq": "Live Exch" if bf_price else "N/A",
                "clob_odds": clob_est,
                "clob_cents": clob_cents,
                "target_odds": round(best_price, 2),
                "target_provider": best_book,
                "history_fair": [fair_odds] * 6,
                "history_target": [round(best_price, 2)] * 6,
                "trader_note": (
                    f"Live API Sync ({sharp_source_label} raw vig {vig_pct:.2f}%). "
                    f"Best screen quote {best_price:.2f} at {best_book} vs Shin fair {fair_odds:.2f} ({edge_pct:+.2f}% EV)."
                ),
                "source": "LIVE_API",
                "_sort_edge": edge_pct,
            }
            best_rows_for_event.append(row)

        # Keep top 2 sides per match (highest EV first) so the grid stays crisp
        best_rows_for_event.sort(key=lambda r: r["_sort_edge"], reverse=True)
        for r in best_rows_for_event[:2]:
            r.pop("_sort_edge", None)
            parsed.append(r)

    return parsed


# =============================================================================
# 6. FASTAPI APP & LIFESPAN
# =============================================================================

async def background_tick_loop() -> None:
    while True:
        await asyncio.sleep(2.5)
        try:
            if state.clients:
                state.step_demo_ticks()
                await state.broadcast(
                    {
                        "type": "tick",
                        "server_ts": int(time.time() * 1000),
                        "mode": state.mode,
                        "live_ticks_enabled": state.live_ticks_enabled,
                        "markets": state.markets,
                        "logs": state.logs[:25],
                    }
                )
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    task = asyncio.create_task(background_tick_loop())
    try:
        yield
    finally:
        task.cancel()


app = FastAPI(title="MST // Quant Sports Trading Terminal", version="2.0.0", lifespan=lifespan)

# Allow both localhost and file:// openings to bridge cleanly without CORS errors
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class SyncRequest(BaseModel):
    sport_key: str = Field(default="upcoming")
    regions: str = Field(default="eu")
    markets: str = Field(default="h2h")


class TradeLogRequest(BaseModel):
    canonical_id: str
    match_label: str
    selection: str
    venue: str
    entry_odds: float
    sharp_fair_odds: float
    stake: float


@app.get("/", response_class=HTMLResponse)
async def serve_terminal() -> HTMLResponse:
    for fname in ("terminal.html", "master_sport_trading_terminal.html"):
        fpath = BASE_DIR / fname
        if fpath.exists():
            return HTMLResponse(content=fpath.read_text(encoding="utf-8"))
    return HTMLResponse(
        content="<h1>terminal.html not found</h1><p>Place terminal.html in the same folder as main.py.</p>",
        status_code=404,
    )


@app.get("/api/health")
async def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "mode": state.mode,
        "has_api_key": state.has_api_key(),
        "clients": len(state.clients),
        "credits": {
            "remaining": state.credits_remaining,
            "used": state.credits_used,
            "last_cost": state.credits_last_cost,
        },
        "last_sync_utc": state.last_sync_utc,
    }


@app.post("/api/sync")
async def manual_sync(req: SyncRequest) -> JSONResponse:
    """
    Credit-safe manual sync endpoint.
    Never auto-polls The Odds API — only spends credits when explicitly clicked.
    """
    api_key = os.getenv("ODDS_API_KEY", "").strip()
    now_str = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    state.last_sync_sport = req.sport_key

    # Demo fallback if no API key configured yet
    if not state.has_api_key():
        state.mode = "DEMO_SIM"
        state.last_sync_utc = now_str
        # Refresh demo lines slightly to demonstrate sync confirmation
        for m in state.markets:
            if m.get("source") == "DEMO":
                idx = m["selection_index"]
                o = m["outcomes"][idx]["sharp_raw"]
                m["outcomes"][idx]["sharp_raw"] = round(max(1.15, o + random.choice([-0.01, 0.0, 0.01])), 2)
        state.add_log(
            "SYNC",
            f"Manual Demo Sync completed ({req.sport_key}) — 0 credits spent. Add ODDS_API_KEY to .env for live Pinnacle/SoftBook quotes.",
        )
        await state.broadcast(state.build_snapshot_payload())
        return JSONResponse(
            {
                "status": "demo_synced",
                "message": "Demo quotes refreshed (0 credits). Add ODDS_API_KEY to .env to pull live books.",
                "mode": state.mode,
                "events_count": len(state.markets),
                "last_sync_utc": state.last_sync_utc,
                "credits": {
                    "remaining": state.credits_remaining,
                    "used": state.credits_used,
                    "last_cost": 0,
                },
            }
        )

    # Real credit-safe fetch from The Odds API v4
    url = f"{ODDS_API_BASE}/sports/{req.sport_key}/odds/"
    params = {
        "apiKey": api_key,
        "regions": req.regions,
        "markets": req.markets,
        "oddsFormat": "decimal",
    }

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(url, params=params)
    except Exception as exc:
        state.add_log("ERR", f"The Odds API network error: {exc}")
        raise HTTPException(status_code=502, detail=f"Network error contacting The Odds API: {exc}")

    # Capture official credit headers on every response
    rem = resp.headers.get("x-requests-remaining")
    used = resp.headers.get("x-requests-used")
    last_cost = resp.headers.get("x-requests-last")
    if rem is not None and rem.isdigit():
        state.credits_remaining = int(rem)
    if used is not None and used.isdigit():
        state.credits_used = int(used)
    if last_cost is not None and last_cost.isdigit():
        state.credits_last_cost = int(last_cost)

    if resp.status_code != 200:
        err_msg = resp.text[:220]
        state.add_log("ERR", f"Odds API HTTP {resp.status_code}: {err_msg}")
        raise HTTPException(status_code=resp.status_code, detail=f"The Odds API error ({resp.status_code}): {err_msg}")

    raw_events = resp.json()
    parsed_markets = parse_odds_api_events(raw_events)
    state.last_sync_utc = now_str

    if parsed_markets:
        state.markets = parsed_markets
        state.mode = "LIVE_API"
        state.add_log(
            "SYNC",
            f"LIVE SYNC OK [{req.sport_key}] -> {len(parsed_markets)} normalized quotes | "
            f"Cost: {state.credits_last_cost or 1} cr | Remaining: {state.credits_remaining}",
        )
    else:
        state.add_log(
            "WARN",
            f"LIVE SYNC [{req.sport_key}] returned 0 multi-book fixtures right now. Keeping previous matrix. "
            f"Remaining credits: {state.credits_remaining}",
        )

    await state.broadcast(state.build_snapshot_payload())
    return JSONResponse(
        {
            "status": "live_synced",
            "message": f"Synced {len(parsed_markets)} live quotes for {req.sport_key}.",
            "mode": state.mode,
            "events_count": len(parsed_markets),
            "last_sync_utc": state.last_sync_utc,
            "credits": {
                "remaining": state.credits_remaining,
                "used": state.credits_used,
                "last_cost": state.credits_last_cost,
            },
        }
    )


@app.post("/api/demo-reset")
async def reset_to_demo() -> Dict[str, Any]:
    state.markets = build_demo_markets()
    state.mode = "API_READY" if state.has_api_key() else "DEMO_SIM"
    state.add_log("SYS", "Reset matrix to built-in Demo Simulation fixtures.")
    await state.broadcast(state.build_snapshot_payload())
    return {"status": "ok", "count": len(state.markets)}


@app.get("/api/blotter")
async def get_blotter() -> Dict[str, Any]:
    return {"trades": fetch_blotter()}


@app.post("/api/blotter")
async def log_trade(req: TradeLogRequest) -> Dict[str, Any]:
    fair_prob = 1.0 / max(1.01, req.sharp_fair_odds)
    edge = (fair_prob * req.entry_odds) - 1.0
    clv_pct = round(((req.entry_odds / max(1.01, req.sharp_fair_odds)) - 1.0) * 100.0, 2)
    est_ev_usd = round(req.stake * edge, 2)

    saved = insert_trade(
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "canonical_id": req.canonical_id,
            "match_label": req.match_label,
            "selection": req.selection,
            "venue": req.venue,
            "entry_odds": round(req.entry_odds, 2),
            "sharp_fair_odds": round(req.sharp_fair_odds, 2),
            "closing_fair_odds": round(req.sharp_fair_odds, 2),
            "clv_pct": clv_pct,
            "stake": round(req.stake, 2),
            "est_ev_usd": est_ev_usd,
        }
    )
    state.add_log("BLOTTER", f"Logged ${saved['stake']:.2f} on {saved['selection']} @ {saved['entry_odds']:.2f} ({saved['venue']})")
    await state.broadcast({"type": "blotter_update", "blotter": fetch_blotter(), "logs": state.logs[:25]})
    return {"status": "logged", "trade": saved}


@app.delete("/api/blotter/{trade_id}")
async def remove_trade(trade_id: int) -> Dict[str, Any]:
    ok = delete_trade(trade_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Trade not found")
    await state.broadcast({"type": "blotter_update", "blotter": fetch_blotter(), "logs": state.logs[:25]})
    return {"status": "deleted", "id": trade_id}


@app.websocket("/ws/quotes")
async def websocket_quotes(websocket: WebSocket) -> None:
    await websocket.accept()
    state.clients.append(websocket)
    state.add_log("WS", f"Client connected ({len(state.clients)} active bridge).")
    try:
        # Immediately push full snapshot so UI transitions to WS: CONNECTED in <20ms
        await websocket.send_text(json.dumps(state.build_snapshot_payload()))

        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except Exception:
                continue

            mtype = msg.get("type")
            if mtype == "ping":
                await websocket.send_text(json.dumps({"type": "pong", "ts": msg.get("ts")}))
            elif mtype == "toggle_ticks":
                state.live_ticks_enabled = bool(msg.get("enabled", True))
                state.add_log("SYS", f"Live simulation ticks {'ENABLED' if state.live_ticks_enabled else 'PAUSED'}.")
                await state.broadcast(
                    {
                        "type": "state_flags",
                        "live_ticks_enabled": state.live_ticks_enabled,
                        "logs": state.logs[:25],
                    }
                )
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if websocket in state.clients:
            state.clients.remove(websocket)

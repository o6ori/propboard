"""Lines-only boards: PrizePicks standard lines for sports with no free player stats (golf, cricket, table tennis).

No model, no picks: just who, what stat, the line, the opponent and when. Lines come from the paid PrizePicks API
(PropLine carries no PrizePicks player lines for these), about 1 credit per 100 lines, so refreshes are manual only.
"""

from __future__ import annotations

import re
import time

import httpx
from fastapi import HTTPException

from core import MIN_REFRESH_SECONDS, PP_KEY, latest_credits, now_iso, read_json, sdir, write_json
from sports import LINES_SPORTS

TOURS = {"PGA": "PGA Tour", "EUROGOLF": "DP World Tour", "LPGA": "LPGA", "LIVGOLF": "LIV Golf"}
NOTE = ("Lines only. There are no free player stats for this sport here, so no pick %, hit rates or reasons: "
        "use it to see what PrizePicks has posted and how lines move. Refreshing costs about 1 PrizePicks credit.")


def config() -> dict:
    out = {}
    for k, c in LINES_SPORTS.items():
        seen = sorted({x["stat"] for x in read_json(sdir(k) / "pp_raw.json", []) or [] if x.get("stat")})
        stats = [(s, s) for s in dict.fromkeys(seen or c["stats"])]
        out[k] = {"label": c["label"], "stats": stats, "log_cols": [], "dvp_positions": [], "has_minutes": False,
                  "lines_only": True}
    return out


async def fetch(sport: str) -> dict:
    c = LINES_SPORTS[sport]
    meta_path = sdir(sport) / "pp_meta.json"
    meta = read_json(meta_path, {}) or {}
    if meta.get("fetched_ts") and time.time() - meta["fetched_ts"] < MIN_REFRESH_SECONDS:
        raise HTTPException(429, "These lines were refreshed under 10 minutes ago.")
    if not PP_KEY:
        raise HTTPException(500, "PRIZEPICKS_API_KEY missing from .env")
    rows, remaining, pages = [], None, 0
    async with httpx.AsyncClient(timeout=60) as client:
        for league in c["leagues"]:
            cursor = None
            for _ in range(10):
                params = {"league": league, "tier": "standard", "view": "compact", "limit": 100}
                if cursor:
                    params["cursor"] = cursor
                r = await client.get("https://prizepicksapi.com/api/v1/projections", params=params, headers={
                    "Authorization": f"Bearer {PP_KEY}", "X-User-Request": "Private props research board refresh"})
                if r.status_code != 200:
                    raise HTTPException(r.status_code, f"PrizePicks API error: {r.text[:300]}")
                pages += 1
                body = r.json()
                rows += [{**x, "league": x.get("league") or league} for x in body.get("data", [])]
                if r.headers.get("x-credits-remaining") is not None:
                    remaining = int(r.headers["x-credits-remaining"])
                cursor = (body.get("meta") or {}).get("next_cursor")
                if not cursor:
                    break
    # Remember each line's first value so moves show up between refreshes.
    old = {(x["player"], x["stat"], x["starts_at"]): x for x in read_json(sdir(sport) / "pp_raw.json", []) or []}
    for x in rows:
        prev = old.get((x.get("player"), x.get("stat"), x.get("starts_at")))
        x["first_line"] = (prev or {}).get("first_line", (prev or {}).get("line", x.get("line")))
        x["first_seen"] = (prev or {}).get("first_seen") or now_iso()
    write_json(sdir(sport) / "pp_raw.json", rows)
    meta = {"fetched_at": now_iso(), "fetched_ts": time.time(), "credits_remaining": remaining,
            "rows": len(rows), "cost": pages, "source": "PrizePicks API"}
    write_json(meta_path, meta)
    return meta


def board(sport: str) -> dict:
    c = LINES_SPORTS[sport]
    rows = []
    for x in read_json(sdir(sport) / "pp_raw.json", []) or []:
        if x.get("tier", "standard") != "standard" or x.get("status", "active") != "active" or x.get("line") is None:
            continue
        team, opp = x.get("team") or "", x.get("opponent") or ""
        rd = re.fullmatch(r"RD\s*(\d)", opp.strip().upper())
        if rd:  # golf: the "opponent" is the round
            team, opp = TOURS.get(x.get("league"), x.get("league") or ""), f"Round {rd.group(1)}"
        first = x.get("first_line")
        rows.append({
            "id": f"{sport}|{x.get('player')}|{x.get('stat')}|{x.get('starts_at')}", "player": x.get("player") or "?",
            "team": team, "opp": opp, "pos": x.get("league") or "", "game": (f"{team} · {opp}" if rd else f"{team} vs {opp}") if opp else team or "—",
            "start": (x.get("starts_at") or "")[:19] + "Z", "stat": x.get("stat"), "line": x["line"], "pp": x["line"],
            "move": {"line": round(x["line"] - first, 1), "open_line": first, "since": x.get("first_seen")}
            if first is not None and first != x["line"] else None,
            "pp_alts": [], "ud": None, "out": False, "headshot": "", "pick": None, "espn_id": None,
            "l5": None, "l10": None, "l20": None, "season": None, "h2h": None, "dvp": None, "pos_group": None,
            "avg10": None, "cons_line": None, "n_books": 0, "fair_over": None, "fair_at_pp_books": 0, "gap": None,
            "ctx": {"flags": []}, "injury": None, "lines_only": True,
        })
    rows.sort(key=lambda r: (r["start"], r["player"]))
    pp_meta = {**(read_json(sdir(sport) / "pp_meta.json", {}) or {}), "credits_remaining": latest_credits("pp_meta.json")}
    return {"rows": rows, "note": NOTE, "meta": {}, "pp_meta": pp_meta,
            "label": c["label"]}

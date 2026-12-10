"""Slips: leg correlation, best-slip search, live tracking and the bankroll."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import time
from datetime import datetime, timedelta, timezone

import httpx
from fastapi import HTTPException

from board import LAST_ROWS, build_board
from core import DATA, ESPN_SITE, UA, get_settings, mean, now_iso, read_json, sdir, write_json
from feeds import get_logs, get_payouts
from model import parse_ts
from sports import SPORTS


# ---------------------------------------------------------------- slip: correlation between legs, live tracking
async def slip_corr(legs: list[dict]) -> list[list[float]]:
    """Pairwise correlation of hit/miss between legs, from games both players played (shrunk for small samples)."""
    n = len(legs)
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        sem = asyncio.Semaphore(6)
        logs = await asyncio.gather(*(
            get_logs(client, sem, l["sport"], str(l["espn_id"])) if l.get("espn_id") and l.get("sport") in SPORTS
            else asyncio.sleep(0, result=[]) for l in legs))
    hits = []
    for l, games in zip(legs, logs):
        h = {}
        for g in games:
            if g["post"] or not SPORTS[l["sport"]]["played"](g["v"]):
                continue
            over = g["v"].get(l["stat"], 0) > l["line"]
            h[g["eid"]] = 1.0 if over == (l["side"] == "O") else 0.0
        hits.append(h)
    R = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            common = [e for e in hits[i] if e in hits[j]]
            if len(common) < 6:
                continue
            xi, xj = [hits[i][e] for e in common], [hits[j][e] for e in common]
            mi, mj = mean(xi), mean(xj)
            vi, vj = mean((x - mi) ** 2 for x in xi), mean((x - mj) ** 2 for x in xj)
            if vi <= 0 or vj <= 0:
                continue
            phi = mean((a - mi) * (b - mj) for a, b in zip(xi, xj)) / math.sqrt(vi * vj)
            r = phi * len(common) / (len(common) + 20)  # shrink toward 0
            R[i][j] = R[j][i] = round(max(min(r, .6), -.6), 3)
    return R


# ---------------------------------------------------------------- best-slip builder
def _hits_dist(ps: list[float]) -> list[float]:
    d = [1.0]
    for p in ps:
        n = [0.0] * (len(d) + 1)
        for k, v in enumerate(d):
            n[k] += v * (1 - p)
            n[k + 1] += v * p
        d = n
    return d


def _chol(A: list[list[float]]) -> list[list[float]] | None:
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = sum(L[i][k] * L[j][k] for k in range(j))
            if i == j:
                v = A[i][i] - s
                if v <= 0:
                    return None
                L[i][j] = math.sqrt(v)
            else:
                L[i][j] = (A[i][j] - s) / L[j][j]
    return L


def _corr_dist(ps: list[float], R: list[list[float]], sims: int = 6000) -> list[float]:
    """Hit-count distribution with legs linked by a Gaussian copula (same method as the slip panel)."""
    import random
    n = len(ps)
    lat = [[1.0 if i == j else max(-.8, min(.8, R[i][j] * 1.4)) for j in range(n)] for i in range(n)]
    L = _chol(lat)
    if L is None:
        return _hits_dist(ps)
    nd = statistics.NormalDist()
    z = [nd.inv_cdf(min(max(p, 1e-6), 1 - 1e-6)) for p in ps]
    rnd = random.Random(7)
    d = [0] * (n + 1)
    for _ in range(sims):
        e = [rnd.gauss(0, 1) for _ in range(n)]
        h = 0
        for i in range(n):
            if sum(L[i][k] * e[k] for k in range(i + 1)) < z[i]:
                h += 1
        d[h] += 1
    return [v / sims for v in d]


def _ev(d: list[float], tab: dict) -> float:
    return sum(d[x["hits"]] * x["multiplier"] for x in tab["payouts"] if x["hits"] < len(d)) - 1


async def best_slip(sport: str, n: int = 3, kind: str = "power"):
    """Search tonight's picks for the entries with the highest expected return, counting how legs move together."""
    n = max(2, min(n, 6))
    pp_tab = await get_payouts()
    ud_tab = get_settings()["ud_payouts"]
    tab = next((t for t in (pp_tab if kind in ("power", "flex") else ud_tab)
                if t["entry_type"] == kind and t["picks"] == n), None)
    if not tab:
        raise HTTPException(400, f"No {kind} payout table for {n} picks")
    rows = LAST_ROWS.get(sport) or (await build_board(sport))["rows"]
    now = datetime.now(timezone.utc)
    best_by_player: dict[str, dict] = {}
    for r in rows:
        if (not r["pick"] or r["pp"] is None or r["out"] or r["line"] != r["pp"] or parse_ts(r["start"]) <= now
                or not r.get("espn_id")):
            continue
        cur = best_by_player.get(r["player"])
        if not cur or r["pick"]["p"] > cur["pick"]["p"]:
            best_by_player[r["player"]] = r
    cand = sorted(best_by_player.values(), key=lambda r: -r["pick"]["p"])[:30]
    if len(cand) < n:
        return {"slips": [], "note": "Not enough upcoming PrizePicks picks."}
    legs = [{"sport": sport, "espn_id": r["espn_id"], "stat": r["stat"], "line": r["line"], "side": r["pick"]["side"]}
            for r in cand]
    R = await slip_corr(legs)
    ps = [r["pick"]["p"] / 100 for r in cand]

    def score(combo):  # quick score: independent legs plus a bonus for positively linked pairs
        d = _hits_dist([ps[i] for i in combo])
        link = sum(R[i][j] for a, i in enumerate(combo) for j in combo[a + 1:])
        return _ev(d, tab) + .15 * link * d[-1] * tab["payouts"][0]["multiplier"]

    beam = [(i,) for i in range(len(cand))]
    for _ in range(n - 1):
        nxt = {}
        for c in beam:
            for j in range(len(cand)):
                if j in c:
                    continue
                k = tuple(sorted(c + (j,)))
                if k not in nxt:
                    nxt[k] = score(k)
        beam = [k for k, _ in sorted(nxt.items(), key=lambda kv: -kv[1])[:60]]
    beam = [c for c in beam if len({cand[i]["team"] for i in c}) >= 2][:15]

    def full(c):
        sub = [[R[i][j] for j in c] for i in c]
        d_ind = _hits_dist([ps[i] for i in c])
        d = _corr_dist([ps[i] for i in c], sub) if any(sub[a][b] for a in range(len(c)) for b in range(len(c)) if a != b) else d_ind
        return {"ev": round(100 * _ev(d, tab), 1), "ev_ind": round(100 * _ev(d_ind, tab), 1),
                "cash": round(100 * sum(d[x["hits"]] for x in tab["payouts"]), 1), "all": round(100 * d[-1], 1),
                "legs": [{k: cand[i][k] for k in ("id", "player", "team", "opp", "game", "stat", "line", "pp", "start", "espn_id")}
                         | {"side": cand[i]["pick"]["side"], "p": cand[i]["pick"]["p"], "src": cand[i]["pick"]["src"],
                            "sport": sport} for i in c]}
    scored = sorted((await asyncio.to_thread(lambda: [full(c) for c in beam])), key=lambda x: -x["ev"])
    out, used = [], []
    for sl in scored:  # keep the 3 best that aren't near-copies of each other
        ids = {l["id"] for l in sl["legs"]}
        if any(len(ids & u) >= n - 1 for u in used) and n > 2:
            continue
        used.append(ids)
        out.append(sl)
        if len(out) == 3:
            break
    return {"kind": kind, "n": n, "pays": tab["payouts"], "candidates": len(cand), "slips": out}


_live_cache: dict[str, tuple[float, object]] = {}


async def _cached_get(client, url: str, params: dict, ttl: float):
    key = url + json.dumps(params, sort_keys=True)
    hit = _live_cache.get(key)
    if hit and time.time() - hit[0] < ttl:
        return hit[1]
    r = await client.get(url, params=params)
    r.raise_for_status()
    js = r.json()
    _live_cache[key] = (time.time(), js)
    return js


async def slip_live(legs: list[dict]) -> list[dict]:
    """Current stat for each leg whose game has started (ESPN scoreboard + live box score)."""
    out = []
    now = datetime.now(timezone.utc)
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        for l in legs:
            res = {"id": l.get("id"), "state": "pre"}
            out.append(res)
            sport = l.get("sport")
            if sport not in SPORTS or not l.get("start") or parse_ts(l["start"]) > now:
                continue
            cfg = SPORTS[sport]
            base = ESPN_SITE.format(path=cfg["espn"])
            ymd = (parse_ts(l["start"]) - timedelta(hours=5)).strftime("%Y%m%d")
            try:
                sb = await _cached_get(client, f"{base}/scoreboard", {"dates": ymd}, 60)
                ev = next((e for e in sb.get("events", []) if any(
                    c.get("team", {}).get("abbreviation") == l.get("team")
                    for c in e.get("competitions", [{}])[0].get("competitors", []))), None)
                if not ev:
                    res["state"] = "unknown"
                    continue
                st = ev.get("status", {}).get("type", {})
                res["state"], res["detail"] = st.get("state", "pre"), st.get("shortDetail", "")
                if res["state"] == "pre" or not cfg["box"]:
                    continue
                js = await _cached_get(client, f"{base}/summary", {"event": ev["id"]}, 45)
                teams = cfg["box"](js, {})
                row = next((r for rows in teams.values() for r in rows if str(r["id"]) == str(l.get("espn_id"))), None)
                res["value"] = None if row is None else (0 if row["dnp"] else row["v"].get(l["stat"], 0))
                res["dnp"] = bool(row and row["dnp"])
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
                res["state"] = "error"
    return out


# ---------------------------------------------------------------- bankroll: entries you actually played
BANK_PATH = DATA / "bankroll.json"


def _leg_result(leg: dict) -> str | None:
    """win / loss / void, or None while ungraded."""
    if leg.get("manual"):
        return leg["manual"]
    sport, pid, start = leg.get("sport"), leg.get("pick_id"), leg.get("start") or ""
    if sport not in SPORTS or not pid:
        return None
    rec = (read_json(sdir(sport, "picks") / f"{start[:10]}.json", {}) or {}).get(pid)
    if not rec or "outcome" not in rec:
        if start and time.time() > parse_ts(start).timestamp() + 40 * 3600:
            return "void"
        return None
    if rec["outcome"] in ("push", "void"):
        return "void"
    return "win" if (rec["outcome"] == "over") == (leg["side"] == "O") else "loss"


async def settle_bankroll() -> dict:
    book = read_json(BANK_PATH, {"entries": []}) or {"entries": []}
    pays = await get_payouts()
    changed = False
    for e in book["entries"]:
        if e.get("status") != "pending":
            continue
        res = [_leg_result(l) for l in e["legs"]]
        for l, r in zip(e["legs"], res):
            l["result"] = r
        if any(r is None for r in res):
            continue
        hits, voids = res.count("win"), res.count("void")
        n_eff = len(res) - voids
        if n_eff < 2:
            mult = 1.0  # refunded
        else:
            table = next((x for x in pays if x["entry_type"] == e["type"] and x["picks"] == n_eff), None)
            mult = next((x["multiplier"] for x in (table or {}).get("payouts", []) if x["hits"] == hits), 0.0)
        e.update(status="settled", hits=hits, voids=voids, payout=round(e["stake"] * mult, 2), settled_at=now_iso())
        changed = True
    if changed:
        write_json(BANK_PATH, book)
    done = [e for e in book["entries"] if e["status"] in ("settled", "manual")]
    staked = sum(e["stake"] for e in done)
    returned = sum(e.get("payout") or 0 for e in done)
    summary = {"entries": len(book["entries"]), "settled": len(done),
               "won": sum(1 for e in done if (e.get("payout") or 0) > e["stake"]),
               "staked": round(staked, 2), "returned": round(returned, 2), "profit": round(returned - staked, 2),
               "roi": round(100 * (returned - staked) / staked, 1) if staked else None,
               "pending_stake": round(sum(e["stake"] for e in book["entries"] if e["status"] == "pending"), 2)}
    return {"summary": summary, "entries": sorted(book["entries"], key=lambda e: e["created"], reverse=True)}

"""Pick history, grading, results, auto-tuned weights, line timing and the replay test."""

from __future__ import annotations

import asyncio
import math
import statistics
import time
from datetime import date, datetime, timedelta, timezone

import httpx

from core import UA, mean, now_iso, read_json, sdir, write_json
from feeds import _q1_state, ensure_box, get_logs, merge_box_stats, q1_logs
from model import DEFAULT_WEIGHTS, EWMA_HALF_LIFE, calib_p, count_var, ewma, fit_calib, hit_rate, load_calib, load_weights, p_over_nb, p_over_normal, parse_ts, shrunk
from sports import SPORTS


# ---------------------------------------------------------------- pick history, grading, results
GRADE_AFTER = {"nba": 3.5 * 3600, "nfl": 4 * 3600, "mlb": 4 * 3600, "nhl": 3.5 * 3600, "cbb": 3.5 * 3600}


def record_picks(sport: str, rows: list[dict]) -> None:
    """Keep each prop's opening and latest pre-game line, odds and pick, for line movement and grading."""
    now = datetime.now(timezone.utc)
    by_day: dict[str, list] = {}
    for r in rows:
        r["move"] = None
        if r["line"] is not None:
            by_day.setdefault(r["start"][:10], []).append(r)
    for day, rs in by_day.items():
        path = sdir(sport, "picks") / f"{day}.json"
        recs = read_json(path, {}) or {}
        changed = False
        for r in rs:
            started = parse_ts(r["start"]) <= now
            fair = r["fair_at_pp"] if r["pp"] is not None else (r["fair_over"] if r["line"] == r["cons_line"] else None)
            rec = recs.get(r["id"])
            if rec is None:
                if started:
                    continue
                rec = recs[r["id"]] = {
                    "id": r["id"], "player": r["player"], "espn_id": r["espn_id"], "team": r["team"],
                    "opp": r["opp"], "stat": r["stat"], "start": r["start"], "first_seen": now_iso(),
                    "open_line": r["line"], "open_fair": fair, "open_pick": r["pick"]}
            if not started and "outcome" not in rec:
                new = {"line": r["line"], "pp": r["pp"] is not None, "fair": fair, "pick": r["pick"], "out": r["out"]}
                if any(rec.get(k) != v for k, v in new.items()):
                    rec.update(new, updated=now_iso())
                    changed = True
                pk = r["pick"] or {}
                snap = {"t": now_iso(), "line": r["line"], "cons": r["cons_line"], "fair": fair,
                        "side": pk.get("side"), "p": pk.get("p")}
                last = (rec.get("snaps") or [{}])[-1]
                if any(last.get(k) != snap[k] for k in ("line", "cons", "fair", "side")):
                    rec.setdefault("snaps", []).append(snap)
                    del rec["snaps"][:-30]
                    changed = True
            dl = (r["line"] or 0) - (rec["open_line"] or 0)
            df = (fair - rec["open_fair"]) if fair is not None and rec.get("open_fair") is not None else 0
            if dl or abs(df) >= 2:
                r["move"] = {"open_line": rec["open_line"], "line": round(dl, 1), "open_fair": rec.get("open_fair"),
                             "fair": round(df, 1), "since": rec["first_seen"]}
        if changed:
            write_json(path, recs)


async def grade(sport: str) -> int:
    """Grade finished props from ESPN game logs (free). Returns how many were graded."""
    cfg, now = SPORTS[sport], time.time()
    files = sorted(sdir(sport, "picks").glob("*.json"))[-60:]
    loaded, todo = {}, {}
    for f in files:
        recs = loaded[f] = read_json(f, {}) or {}
        for rec in recs.values():
            if "outcome" in rec or not rec.get("espn_id") or rec.get("line") is None:
                continue
            if now >= parse_ts(rec["start"]).timestamp() + GRADE_AFTER.get(sport, 4 * 3600):
                todo.setdefault(rec["espn_id"], []).append(rec)
    if not todo:
        return 0
    ids = list(todo)
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        sem = asyncio.Semaphore(8)
        logs = await asyncio.gather(*(get_logs(
            client, sem, sport, i,
            max(parse_ts(r["start"]).timestamp() for r in todo[i]) + GRADE_AFTER.get(sport, 4 * 3600))
            for i in ids))
    n = 0
    for i, games in zip(ids, logs):
        for rec in todo[i]:
            t0 = parse_ts(rec["start"])
            d0 = t0.date()
            near = [g for g in games if abs((date.fromisoformat(g["date"]) - d0).days) <= 1]
            g = next((g for g in near if g["opp"] == rec["opp"]), None) or next(
                (g for g in near if g["date"] == rec["start"][:10]), None)
            if g is None:
                if now > t0.timestamp() + 36 * 3600:  # never showed up in his log: didn't play
                    rec.update(outcome="void", actual=None)
                    n += 1
                continue
            if rec["stat"] in (cfg.get("box_stats") or []):
                await ensure_box(sport, g["eid"])
                merge_box_stats(sport, i, [g])
                if rec["stat"] not in g["v"]:
                    continue  # box score not available yet
            if not cfg["played"](g["v"]):
                rec.update(outcome="void", actual=0)
            else:
                v = g["v"].get(rec["stat"], 0)
                rec.update(actual=v, outcome="over" if v > rec["line"] else "under" if v < rec["line"] else "push")
            rec["graded_at"] = now_iso()
            n += 1
    if n:
        for f, recs in loaded.items():
            write_json(f, recs)
    return n


def results(sport: str, days: int = 30, pp_only: bool = False) -> dict:
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    recs = []
    for f in sorted(sdir(sport, "picks").glob("*.json")):
        if f.stem >= cutoff:
            recs.extend((read_json(f, {}) or {}).values())
    now = datetime.now(timezone.utc)
    picked = [r for r in recs if r.get("pick") and (r.get("pp") or not pp_only)]
    graded = []
    for r in picked:
        if r.get("outcome") in ("over", "under"):
            graded.append({**r, "won": (r["outcome"] == "over") == (r["pick"]["side"] == "O")})
    pending = sum(1 for r in picked if "outcome" not in r and parse_ts(r["start"]) <= now)

    def agg(items):
        n = len(items)
        w = sum(1 for x in items if x["won"])
        return {"n": n, "wins": w, "pct": round(100 * w / n, 1) if n else None,
                "pred": round(mean(x["pick"]["p"] for x in items), 1) if n else None}

    buckets = []
    for lo, hi in ((50, 55), (55, 60), (60, 65), (65, 70), (70, 101)):
        buckets.append({"label": f"{lo}–{hi if hi < 101 else '100'}%",
                        **agg([x for x in graded if lo <= x["pick"]["p"] < hi])})
    by_stat = sorted(({"stat": k, **agg([x for x in graded if x["stat"] == k])}
                      for k in {x["stat"] for x in graded}), key=lambda d: -d["n"])
    by_src = [{"label": "With sportsbook odds", **agg([x for x in graded if "books" in x["pick"]["src"]])},
              {"label": "Without sportsbook odds", **agg([x for x in graded if "books" not in x["pick"]["src"]])}]
    days_map: dict[str, list] = {}
    for x in graded:
        days_map.setdefault(x["start"][:10], []).append(x)
    daily, top6 = [], []
    for d in sorted(days_map, reverse=True):
        items = days_map[d]
        best = sorted([x for x in items if x.get("pp")], key=lambda x: -x["pick"]["p"])[:6]
        top6.extend(best)
        daily.append({"date": d, **agg(items), "top6": agg(best)})
    # Closing line value: did the books move toward the side we first picked?
    clv_items = []
    for r in recs:
        op, o_f, c_f = r.get("open_pick"), r.get("open_fair"), r.get("fair")
        if op and o_f is not None and c_f is not None and parse_ts(r["start"]) <= now:
            sgn = 1 if op["side"] == "O" else -1
            clv_items.append({"move": sgn * (c_f - o_f), "close": c_f if sgn > 0 else 100 - c_f})
    moved = [x for x in clv_items if x["move"] != 0]
    clv = {"n": len(clv_items), "moved": len(moved),
           "avg_move": round(mean(x["move"] for x in moved), 2) if moved else None,
           "toward": round(100 * sum(1 for x in moved if x["move"] > 0) / len(moved), 1) if moved else None,
           "close_fav": round(100 * sum(1 for x in clv_items if x["close"] > 50) / len(clv_items), 1) if clv_items else None}
    # Whole-model score: Brier and log loss of the stated %, against a coin flip (0.25 / 0.693). Unlike hit rate,
    # these reward saying 70% only when 70% is right, so they show whether a formula change really helped.
    score = None
    if graded:
        ps = [(min(max(x["pick"]["p"] / 100, .01), .99), x["won"]) for x in graded]
        brier = mean((p - y) ** 2 for p, y in ps)
        score = {"n": len(ps), "brier": round(brier, 4), "logloss": round(mean(-math.log(p if y else 1 - p) for p, y in ps), 4),
                 "skill": round(100 * (1 - brier / .25), 1)}
    recent = sorted(graded + [r for r in picked if r.get("outcome") == "push"],
                    key=lambda r: r["start"], reverse=True)[:200]
    return {"sport": sport, "days": days, "tracked": len(recs), "picked": len(picked), "pending": pending,
            "overall": agg(graded), "score": score, "top6": agg(top6), "buckets": buckets, "by_src": by_src, "by_stat": by_stat,
            "daily": daily, "clv": clv, "weights": read_json(sdir(sport) / "weights.json", {}) or {"status": "waiting", "n": len(graded)},
            "recent": [{k: r.get(k) for k in ("player", "team", "opp", "stat", "start", "line", "open_line", "pick",
                                             "actual", "outcome", "won", "pp")} for r in recent]}


def tune(sport: str, min_n: int = 300) -> dict:
    """Refit the books / projection / history weights and overall stretch from graded picks (log loss)."""
    rows = []
    for f in sorted(sdir(sport, "picks").glob("*.json"))[-120:]:
        for r in (read_json(f, {}) or {}).values():
            pk = r.get("pick") or {}
            if r.get("outcome") in ("over", "under") and pk.get("parts"):
                rows.append((pk["parts"], 1 if r["outcome"] == "over" else 0))
    out = {"status": "waiting", "n": len(rows), "min_n": min_n, "fitted_at": now_iso()}
    if len(rows) < min_n:
        write_json(sdir(sport) / "weights.json", out)
        return out

    def loss(W):
        tot = 0.0
        for pa, y in rows:
            comps = [(pa["b"], W["b"]), (pa["m"], W["m"]), (pa["h"], W["h"] * pa.get("hm", 1))]
            comps = [(v, w) for v, w in comps if v is not None and w > 0]
            if not comps:
                p = .5
            else:
                p = sum(v * w for v, w in comps) / sum(w for _, w in comps)
                p = min(max(.5 + (p - .5) * pa["d"] * W["s"], .02), .98)
            tot -= math.log(p if y else 1 - p)
        return tot / len(rows)

    base = loss(DEFAULT_WEIGHTS)
    best, best_l = dict(DEFAULT_WEIGHTS), base
    steps = [i / 20 for i in range(21)]
    for b in steps:
        for m in steps:
            h = round(1 - b - m, 2)
            if h < 0:
                continue
            for sc in (.6, .7, .8, .9, 1.0, 1.1, 1.2, 1.3):
                W = {"b": b, "m": m, "h": h, "s": sc}
                l_ = loss(W)
                if l_ < best_l:
                    best, best_l = W, l_
    improved = base - best_l > .002
    out.update(status="fitted" if improved else "default", default_logloss=round(base, 4),
               logloss=round(best_l, 4), **(best if improved else DEFAULT_WEIGHTS))
    write_json(sdir(sport) / "weights.json", out)
    return out


# ---------------------------------------------------------------- when to play: how lines and results change with timing
TIMING_BUCKETS = [(24, 1e9, "24h+ before"), (12, 24, "12–24h before"), (6, 12, "6–12h before"),
                  (2, 6, "2–6h before"), (0, 2, "Under 2h before")]


def timing(sport: str, days: int = 90) -> dict:
    """For graded picks with line snapshots: how the pick did at the line available at each point before the game,
    and whether PrizePicks lines tended to move against the side we liked after we first saw them."""
    cutoff = (date.today() - timedelta(days=days)).isoformat()
    by_bucket = {lbl: [] for _, _, lbl in TIMING_BUCKETS}
    moves = {"n": 0, "against": 0, "toward_books": 0, "with_books": 0}
    for f in sorted(sdir(sport, "picks").glob("*.json")):
        if f.stem < cutoff:
            continue
        for rec in (read_json(f, {}) or {}).values():
            snaps, actual = rec.get("snaps") or [], rec.get("actual")
            if actual is None or not snaps:
                continue
            start = parse_ts(rec["start"])
            for sn in snaps:
                if not sn.get("side") or sn["line"] is None or actual == sn["line"]:
                    continue
                hb = (start - parse_ts(sn["t"])).total_seconds() / 3600
                lbl = next((l for lo, hi, l in TIMING_BUCKETS if lo <= hb < hi), None)
                if lbl:
                    by_bucket[lbl].append(((actual > sn["line"]) == (sn["side"] == "O"), sn.get("p") or 50))
            a, b = snaps[0], snaps[-1]
            if a.get("side") and a["line"] is not None and b["line"] is not None and a["line"] != b["line"]:
                moves["n"] += 1
                up = b["line"] > a["line"]
                moves["against"] += (a["side"] == "O") == up
                if a.get("cons") is not None:
                    moves["with_books"] += 1
                    moves["toward_books"] += abs(b["line"] - (b.get("cons") or a["cons"])) < abs(a["line"] - a["cons"])
    buckets = [{"label": lbl, "n": len(v), "pct": round(100 * sum(w for w, _ in v) / len(v), 1) if v else None,
                "pred": round(mean(p for _, p in v), 1) if v else None} for lbl, v in by_bucket.items()]
    advice = "Not enough data yet: this needs a few weeks of graded picks seen at more than one time."
    if moves["n"] >= 30:
        share = moves["against"] / moves["n"]
        if share >= .57:
            advice = f"Lines moved against the side we liked {100 * share:.0f}% of the time after we first saw them: play early."
        elif share <= .43:
            advice = f"Lines moved our way {100 * (1 - share):.0f}% of the time: waiting has paid off, play closer to start."
        else:
            advice = f"No clear pattern ({100 * share:.0f}% of moves went against us): timing doesn't seem to matter much."
    return {"buckets": buckets, "moves": {**moves, "against_pct": round(100 * moves["against"] / moves["n"], 1) if moves["n"] else None,
                                          "toward_books_pct": round(100 * moves["toward_books"] / moves["with_books"], 1)
                                          if moves["with_books"] else None}, "advice": advice}


def calibrate(sport: str) -> dict:
    """Refit from graded picks (by whether books were involved) plus the free replay for picks without books."""
    pairs = {"books": [], "nobooks": []}
    for f in sorted(sdir(sport, "picks").glob("*.json"))[-120:]:
        for r in (read_json(f, {}) or {}).values():
            pk = r.get("pick") or {}
            if r.get("outcome") in ("over", "under") and pk.get("p"):
                kind = "books" if "books" in pk.get("src", "") else "nobooks"
                pairs[kind].append(((pk.get("p_raw") or pk["p"]) / 100, (r["outcome"] == "over") == (pk["side"] == "O")))
    graded = {k: len(v) for k, v in pairs.items()}
    pairs["nobooks"] += [(c, y) for c, y, _ in replay_preds(sport)]
    out = {"fitted_at": now_iso(), "graded": graded, "replay": len(pairs["nobooks"]) - graded["nobooks"]}
    for k, v in pairs.items():
        cur = fit_calib(v)
        if cur:
            out[k] = cur
    write_json(sdir(sport) / "calib.json", out)
    return out


# ---------------------------------------------------------------- replay test (free, from cached game logs)
REPLAY_STATS = {"nba": ["PTS", "REB", "AST", "PRA"], "cbb": ["PTS", "REB", "AST"], "nhl": ["SOG", "PTS", "HIT"],
                "nfl": ["REC", "REC_YDS", "RUSH_YDS", "PASS_YDS"], "mlb": ["H", "TB", "K"], "epl": ["SHOT", "SOT"], "cfb": ["REC_YDS", "RUSH_YDS", "PASS_YDS"], "nba1q": ["PTS", "REB", "AST", "PRA"]}


def replay(sport: str) -> dict:
    """Re-run the history + projection parts of the pick on past games, using only earlier games and a line
    set near the player's recent average. Tests calibration of those parts (no sportsbook odds involved)."""
    preds = replay_preds(sport)
    if not preds:
        return {"n": 0}
    calib = load_calib(sport)
    buckets = []
    for lo, hi in ((50, 55), (55, 60), (60, 65), (65, 101)):
        b = [(p, y) for p, y, _ in preds if lo <= 100 * p < hi]
        if b:
            fixed = [calib_p(calib, "nobooks", p) for p, _ in b]
            buckets.append({"label": f"{lo}–{hi if hi < 101 else 100}%", "n": len(b),
                            "pct": round(100 * sum(y for _, y in b) / len(b), 1),
                            "pred": round(100 * mean(p for p, _ in b), 1),
                            "fixed": round(100 * mean(fixed), 1)})
    hits = sum(y for _, y, _ in preds)
    return {"n": len(preds), "pct": round(100 * hits / len(preds), 1), "pred": round(100 * mean(p for p, _, _ in preds), 1),
            "buckets": buckets, "built_at": now_iso()}


def replay_preds(sport: str) -> list[tuple]:
    W = load_weights(sport)
    cfg = SPORTS[sport]
    preds = []
    if cfg.get("q1"):
        q1_logs("")  # build the index
        sources = [(aid, list(g)) for aid, g in list((_q1_state["index"] or {}).items())[:800]]
    else:
        sources = [(f.stem, read_json(f, []) or []) for f in sorted(sdir(sport, "logs").glob("*.json"))[:800]]
    for pid, raw_games in sources:
        games = [g for g in raw_games if not g.get("post") and cfg["played"](g["v"])]
        merge_box_stats(sport, pid, games)
        games = list(reversed(games))  # oldest first
        for stat in REPLAY_STATS.get(sport, []):
            vals = [g["v"].get(stat) for g in games]
            if any(v is None for v in vals) or len(vals) < 12:
                continue
            for i in range(max(10, len(vals) - 15), len(vals)):
                prior, actual = vals[:i], vals[i]
                line = math.floor(mean(prior[-10:])) + .5
                if line < 1:
                    continue
                rec = list(reversed(prior))
                l5, l10, sea = hit_rate(rec[:5], line), hit_rate(rec[:10], line), hit_rate(rec, line)
                parts = [(shrunk(l5), .20), (shrunk(l10), .35), (shrunk(sea), .45)]
                parts = [(v, w) for v, w in parts if v is not None]
                hist = sum(v * w for v, w in parts) / sum(w for _, w in parts)
                hist = .5 + (hist - .5) * min(1.0, (sea or {"n": 0})["n"] / 8)
                mu = ewma(rec, cfg.get("ewma_hl", EWMA_HALF_LIFE))
                pm = (p_over_nb(mu, count_var(rec, mu), line) if mean(rec) < 6 and min(rec) >= 0
                      else p_over_normal(mu, max(statistics.pstdev(rec), 1.0), line))
                p = (W["m"] * pm + W["h"] * hist) / (W["m"] + W["h"]) if W["m"] + W["h"] > 0 else hist
                p = min(max(.5 + (p - .5) * .75 * W["s"], .02), .98)
                if actual == line:
                    continue
                preds.append((max(p, 1 - p), (actual > line) == (p >= .5), stat))
    return preds

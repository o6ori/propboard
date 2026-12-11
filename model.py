"""The pick model: context, projections, game environment, calibration and the 'why' text."""

from __future__ import annotations

import math
import statistics
from datetime import date, datetime

from core import mean, read_json, sdir
from feeds import BOXES
from sports import SPORTS


# ---------------------------------------------------------------- context: injuries, role, minutes, teammates
def hit_rate(values: list[float], line: float) -> dict | None:
    if not values:
        return None
    hits = sum(v > line for v in values)
    n = sum(v != line for v in values)  # an exact hit on a whole-number line is a push: leave it out
    if not n:
        return None
    return {"hits": hits, "n": n, "pct": round(100 * hits / n)}


def shrunk(h: dict | None, k: float = 3.0) -> float | None:
    """Hit rate pulled toward 50% so 2-for-2 doesn't read as 100%."""
    return None if not h else (h["hits"] + k * 0.5) / (h["n"] + k)


def p_over_normal(proj: float, sd: float, line: float) -> float:
    """P(over), leaving out pushes on whole-number lines (PrizePicks voids those legs)."""
    cdf = lambda x: 0.5 * (1 + math.erf((x - proj) / (sd * math.sqrt(2))))
    po = 1 - cdf(math.floor(line) + 0.5)
    if line != int(line):
        return po
    pu = cdf(line - 0.5)
    return po / (po + pu) if po + pu > 0 else .5


def is_out(cfg: dict, inj: dict | None) -> bool:
    return bool(inj) and inj["status"].lower() in cfg["out_statuses"]


def player_context(sport: str, info: dict, games: list[dict], stat: str, line: float | None,
                   out_teammates: list[dict]) -> dict:
    """Role, expected minutes, projection and with/without splits for one prop."""
    cfg, boxes = SPORTS[sport], BOXES.get(sport, {})
    ctx: dict = {"flags": []}

    def my_row(g):
        box = boxes.get(g["eid"]) or {}
        for rows in box.values():
            for r in rows:
                if r["id"] == info["id"]:
                    return r
        return None

    # Starting role (NBA box scores mark starters).
    if cfg["has_minutes"]:
        starts = [(g, (my_row(g) or {}).get("starter")) for g in games[:15]]
        known = [(g, s) for g, s in starts if s is not None]
        if known:
            last2 = [s for _, s in known[:2]]
            rate = sum(1 for _, s in known if s) / len(known)
            ctx["starter_now"] = bool(known[0][1])
            ctx["start_rate"] = round(100 * rate)
            if len(last2) == 2 and all(last2) and rate < .5:
                ctx["flags"].append({"t": "New starter", "k": "up"})
            elif len(last2) == 2 and not any(last2) and rate >= .5:
                ctx["flags"].append({"t": "Moved to bench", "k": "down"})

    # Teammates out tonight: how did he do in past games they also missed?
    if out_teammates:
        without = []
        for g in games:
            box = boxes.get(g["eid"])
            if not box:
                continue
            played = {r["id"] for rows in box.values() for r in rows if not r["dnp"]}
            if all(t["id"] not in played for t in out_teammates):
                without.append(g)
        names = [t["name"] for t in out_teammates]
        ctx["out_teammates"] = names
        if without:
            vals = [g["v"].get(stat, 0) for g in without]
            ctx["without"] = {"n": len(vals), "avg": round(mean(vals), 1),
                              "hit": hit_rate(vals, line) if line is not None else None}
            if cfg["has_minutes"]:
                ctx["without"]["min"] = round(mean(g["v"].get("MIN", 0) for g in without), 1)

    # Minutes trend and projection (NBA).
    if cfg["has_minutes"] and games:
        mins = [g["v"].get("MIN", 0) for g in games]
        season_min, l5_min = mean(mins), mean(mins[:5])
        ctx["min_season"], ctx["min_l5"] = round(season_min, 1), round(l5_min, 1)
        if l5_min - season_min >= 3:
            ctx["flags"].append({"t": f"Min ↑ {l5_min - season_min:+.1f}", "k": "up"})
        elif l5_min - season_min <= -3:
            ctx["flags"].append({"t": f"Min ↓ {l5_min - season_min:+.1f}", "k": "down"})
        if "starter_now" in ctx:
            same_role = [g for g in games[:10] if (my_row(g) or {}).get("starter") == ctx["starter_now"]][:5]
            base = mean((g["v"].get("MIN", 0) for g in same_role), l5_min) if len(same_role) >= 2 else l5_min
        else:
            base = l5_min
        w = ctx.get("without")
        exp = .5 * base + .5 * w["min"] if w and w["n"] >= 3 and "min" in w else base
        ctx["exp_min"] = round(exp, 1)

        def rate(gs):
            m = sum(g["v"].get("MIN", 0) for g in gs)
            return sum(g["v"].get(stat, 0) for g in gs) / m if m else 0

        played = [g for g in games if g["v"].get("MIN", 0) > 0]
        if len(played) >= 3:
            per_min = .5 * rate(played) + .5 * rate(played[:10])
            proj = per_min * exp
            vals = [g["v"].get(stat, 0) for g in played]
            sd = max(statistics.pstdev(vals) if len(vals) >= 5 else math.sqrt(max(proj, 1)) + 1, 1.0)
            ctx["proj"] = round(proj, 1)
            ctx["_sd"], ctx["_per_min"] = sd, per_min
            if line is not None:
                ctx["p_model"] = p_over_normal(proj, sd, line)
    return ctx


DEFAULT_WEIGHTS = {"b": .55, "m": .25, "h": .20, "s": 1.0}


def load_weights(sport: str) -> dict:
    w = read_json(sdir(sport) / "weights.json", {}) or {}
    return {k: w[k] for k in DEFAULT_WEIGHTS} if w.get("status") == "fitted" else dict(DEFAULT_WEIGHTS)


def pick(book_p: float | None, l5, l10, season, ctx: dict, inj: dict | None, cfg: dict,
         W: dict | None = None) -> dict | None:
    """Estimated chance the more likely side hits, from the signals available.

    Weights (renormalized over what exists): sportsbook no-vig at the same line 55%,
    minutes-based projection 25%, hit-rate history 20% (half of it from games without
    tonight's missing teammates when there are 3+ such games). Without book odds the
    result is pulled 25% toward 50%; a questionable/day-to-day tag pulls it another 40%.
    """
    if is_out(cfg, inj):
        return None
    parts = [(shrunk(l5), .20), (shrunk(l10), .35), (shrunk(season), .45)]
    parts = [(v, w) for v, w in parts if v is not None]
    hist = sum(v * w for v, w in parts) / sum(w for _, w in parts) if parts else None
    wo = ctx.get("without")
    if hist is not None and wo and wo["n"] >= 3 and wo.get("hit"):
        hist = .5 * hist + .5 * shrunk(wo["hit"])
    W = W or DEFAULT_WEIGHTS
    comps, src = [], []
    hm = .5 if ctx.get("mismatch") else 1.0
    if book_p is not None:
        comps.append((book_p / 100, W["b"])); src.append("books")
    if ctx.get("p_model") is not None:
        comps.append((ctx["p_model"], W["m"])); src.append("projection")
    if hist is not None:
        # Small samples and lines far from the player's usual output (a likely role change) get less say.
        n = season["n"] if season else 0
        hist = .5 + (hist - .5) * min(1.0, n / 8)
        comps.append((hist, W["h"] * hm)); src.append("history")
    if not comps or sum(w for _, w in comps) <= 0:
        return None
    p = sum(v * w for v, w in comps) / sum(w for _, w in comps)
    damp = (.75 if book_p is None else 1) * (.6 if ctx.get("mismatch") else 1) * (.6 if inj and inj["status"] else 1)
    p = min(max(.5 + (p - .5) * damp * W["s"], .02), .98)
    parts = {"b": None if book_p is None else round(book_p / 100, 4),
             "m": None if ctx.get("p_model") is None else round(ctx["p_model"], 4),
             "h": None if hist is None else round(hist, 4), "hm": hm, "d": round(damp, 3)}
    return {"side": "O" if p >= .5 else "U", "p": round(100 * max(p, 1 - p), 1), "src": " + ".join(src),
            "po": round(p, 4), "parts": parts}


# ---------------------------------------------------------------- rest, line shopping, goblin/demon odds
def apply_rest(sport: str, row: dict, ctx: dict, games: list) -> None:
    """Flag NBA back-to-backs, 3-in-4s and long rest (flags only: see the measured effect below)."""
    if sport != "nba" or not games:
        return
    d0 = date.fromisoformat(row["start"][:10])
    prev = [d for d in (date.fromisoformat(g["date"]) for g in games) if d < d0]
    if not prev:
        return
    gap = (d0 - prev[0]).days
    in3 = sum(1 for d in prev if (d0 - d).days <= 3)
    ctx["rest_days"] = gap - 1
    # Flag only, no minutes cut: across 618 cached NBA back-to-back games (2026-12-11), players who suited up
    # averaged +3.1% (±1.6) more minutes than usual, and 3-in-4s +1.4% (±2.1). The risk is a rest day, not fewer
    # minutes, and the injury feed / lineups catch that.
    if gap == 1:
        ctx["flags"].append({"t": "Back-to-back", "k": "warn"})
    elif in3 >= 2:
        ctx["flags"].append({"t": "3 in 4 nights", "k": "warn"})
    elif 5 <= gap < 10:
        ctx["flags"].append({"t": f"{gap - 1} days rest", "k": "info"})


def line_shop(row: dict) -> dict | None:
    """Another DFS app with a better line for the pick's side than PrizePicks."""
    pk, pp = row.get("pick"), row.get("pp")
    if not pk or pp is None:
        return None
    others = [(name, row.get(k)) for name, k in (("Underdog", "ud"), ("Sleeper", "sleeper")) if row.get(k) is not None]
    better = [(n, ln) for n, ln in others if (ln <= pp - .5 if pk["side"] == "O" else ln >= pp + .5)]
    if not better:
        return None
    n, ln = (min if pk["side"] == "O" else max)(better, key=lambda x: x[1])
    return {"app": n, "line": ln, "diff": round(abs(ln - pp), 1)}


def alt_probs(row: dict, ctx: dict, series: list) -> None:
    """Chance of going over each goblin/demon line (they're More-only)."""
    if not row.get("pp_alts"):
        return
    sd = ctx.get("_sd") or (statistics.pstdev(series) if len(series) >= 5 else math.sqrt(max(mean(series, 1), 1)) + 1)
    sd = max(sd, 1.0)
    nd = statistics.NormalDist()
    if ctx.get("proj") is not None:
        mu = ctx["proj"]
    elif row.get("cons_line") is not None and row.get("fair_over") is not None:
        mu = math.floor(row["cons_line"]) + .5 + sd * nd.inv_cdf(min(max(row["fair_over"] / 100, .02), .98))
    elif series:
        mu = .5 * mean(series[:10]) + .5 * mean(series)
    else:
        mu = None
    for a in row["pp_alts"]:
        emp = shrunk(hit_rate(series, a["line"])) if series else None
        pn = None if mu is None else 1 - nd.cdf((math.floor(a["line"]) + .5 - mu) / sd)
        vals = [v for v in (pn, emp) if v is not None]
        a["p"] = round(100 * sum(vals) / len(vals), 1) if vals else None


# ---------------------------------------------------------------- game environment (spreads / totals)
ENV_RULES = {"nba": {"total": 6, "blowout": 10}, "nfl": {"total": 4, "blowout": 9.5}, "mlb": {"total": 1, "blowout": 99},
             "nhl": {"total": .75, "blowout": 99}, "cbb": {"total": 8, "blowout": 15}, "cfb": {"total": 6, "blowout": 17},
             "epl": {"total": .5, "blowout": 99}, "nba1q": {"total": 6, "blowout": 99}}


def parse_ts(s: str) -> datetime:
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def game_env(sport: str) -> tuple[dict, float | None]:
    """Median spread and total per team per game, from the last odds pull."""
    by_team: dict[str, list] = {}
    totals = []
    for g in read_json(sdir(SPORTS[sport].get("games_from", sport)) / "games_raw.json", []) or []:
        tot, spr = [], []
        for b in g.get("bookmakers", []):
            for m in b.get("markets", []):
                for o in m.get("outcomes", []):
                    if o.get("point") is None:
                        continue
                    if m["key"] == "totals" and o["name"] == "Over":
                        tot.append(o["point"])
                    elif m["key"] == "spreads" and o["name"] == g["home_team"]:
                        spr.append(o["point"])
        if not tot and not spr:
            continue
        total = statistics.median(tot) if tot else None
        sh = statistics.median(spr) if spr else None
        if total:
            totals.append(total)
        by_team.setdefault(g["home_team"], []).append({"total": total, "spread": sh, "start": g["commence_time"]})
        by_team.setdefault(g["away_team"], []).append(
            {"total": total, "spread": -sh if sh is not None else None, "start": g["commence_time"]})
    return by_team, (mean(totals) if totals else None)


def env_lookup(env_by_team: dict, team: str | None):
    """Exact team name, or the longest odds-feed name that prefixes it ("Iowa State" for "Iowa State Cyclones")."""
    if not team:
        return None
    if team in env_by_team:
        return env_by_team[team]
    keys = [k for k in env_by_team if team.startswith(k + " ")]
    return env_by_team[max(keys, key=len)] if keys else None


def apply_env(sport: str, row: dict, ctx: dict, envs: list | None, lg_total: float | None, series: list) -> None:
    """Flag high/low totals and blowout risk; scale the NBA projection by pace, DvP and blowout minutes."""
    row["env"] = None
    if not envs:
        return
    t0 = parse_ts(row["start"])
    env = min(envs, key=lambda e: abs((parse_ts(e["start"]) - t0).total_seconds()))
    if abs((parse_ts(env["start"]) - t0).total_seconds()) > 6 * 3600:
        return
    rules, total, spread = ENV_RULES.get(sport, {"total": 99, "blowout": 99}), env["total"], env["spread"]
    out = {"total": total, "spread": spread, "lg_total": round(lg_total, 1) if lg_total else None}
    if total and lg_total:
        if total - lg_total >= rules["total"]:
            ctx["flags"].append({"t": f"High total {total:g}", "k": "up"})
        elif total - lg_total <= -rules["total"]:
            ctx["flags"].append({"t": f"Low total {total:g}", "k": "down"})
    if spread is not None and abs(spread) >= rules["blowout"]:
        ctx["flags"].append({"t": f"Blowout risk {spread:+g}", "k": "warn"})
    if ctx.get("proj") is not None and ctx.get("_per_min") is not None:
        f_pace = min(max(1 + .5 * (total / lg_total - 1), .94), 1.06) if total and lg_total else 1.0
        d = row.get("dvp")
        f_dvp = min(max(1 + .4 * (d["allowed"] / d["lg"] - 1), .93), 1.07) if d and d.get("lg") else 1.0
        exp = ctx["exp_min"]
        if spread is not None and abs(spread) >= 10 and ctx.get("starter_now"):
            exp *= .95 if abs(spread) < 13 else .92
        proj = ctx["_per_min"] * exp * f_pace * f_dvp
        ctx["exp_min"], ctx["proj"] = round(exp, 1), round(proj, 1)
        if row["line"] is not None:
            ctx["p_model"] = p_over_normal(proj, ctx["_sd"], row["line"])
        out.update(f_pace=round(f_pace, 3), f_dvp=round(f_dvp, 3))
    row["env"] = out


RUSH_STATS = {"RUSH_YDS", "RUSH_ATT"}


PASS_STATS = {"PASS_YDS", "PASS_TD", "CMP", "PASS_ATT", "REC", "REC_YDS", "TGT"}


def p_over_poisson(mu: float, line: float) -> float:
    k = math.floor(line)  # over needs k+1 or more
    pmf = [math.exp(-mu)]
    for i in range(1, k + 1):
        pmf.append(pmf[-1] * mu / i)
    po = max(0.0, 1 - sum(pmf))
    if line != int(line):
        return po
    pu = sum(pmf[:-1])  # strictly under; exactly k is a push
    return po / (po + pu) if po + pu > 0 else .5


EWMA_HALF_LIFE = 12  # games; replay-tested 2026-12-11: beat .5*L5 + .5*season in every sport (log loss .6726 -> .6652)


def ewma(series: list, half_life: float = EWMA_HALF_LIFE) -> float:
    """Recency-weighted average (newest game first): a game's weight halves every `half_life` games back."""
    w = [0.5 ** (i / half_life) for i in range(len(series))]
    return sum(a * b for a, b in zip(w, series)) / sum(w)


NB_SHRINK = 10  # pseudo-games of Poisson variance mixed into a player's own variance (replay-tested 2026-12-11)


def count_var(series: list, mu: float) -> float:
    """A player's game-to-game variance for a count stat, shrunk toward Poisson (variance = mean)."""
    n = len(series)
    s2 = statistics.pvariance(series) if n >= 2 else mu
    return (n * s2 + NB_SHRINK * mu) / (n + NB_SHRINK)


def p_over_nb(mu: float, var: float, line: float) -> float:
    """Gamma-Poisson (negative binomial): like Poisson, but allows the extra spread real counts show."""
    if var <= mu * 1.0001:
        return p_over_poisson(mu, line)
    r = mu * mu / (var - mu)
    q = mu / (r + mu)
    k = math.floor(line)
    pmf = [(1 - q) ** r]
    for i in range(k):
        pmf.append(pmf[-1] * (i + r) / (i + 1) * q)
    po = max(0.0, 1 - sum(pmf))
    if line != int(line):
        return po
    pu = sum(pmf[:-1])
    return po / (po + pu) if po + pu > 0 else .5


def generic_proj(sport: str, row: dict, ctx: dict, series: list, lg_total: float | None) -> None:
    """Projection for sports without a minutes model: recent/season average scaled by defense, game total,
    NFL game script and snap trend. Small counts use a Poisson model, bigger ones a normal model."""
    if sport == "nba" or ctx.get("proj") is not None or len(series) < 5 or row["line"] is None:
        return
    # A suspected role change keeps the recent-heavy blend: older games describe a different role.
    base = (.8 * mean(series[:5]) + .2 * mean(series)) if ctx.get("mismatch") else ewma(
        series, SPORTS[sport].get("ewma_hl", EWMA_HALF_LIFE))
    f = 1.0
    d = row.get("dvp")
    if d and d.get("lg"):
        f *= min(max(1 + .5 * (d["allowed"] / d["lg"] - 1), .9), 1.1)
    env = row.get("env") or {}
    if env.get("total") and lg_total:
        f *= min(max(1 + .5 * (env["total"] / lg_total - 1), .94), 1.06)
    sp = env.get("spread")
    if sport in ("nfl", "cfb") and sp is not None:
        if row["stat"] in RUSH_STATS:
            f *= min(max(1 - .01 * sp, .92), 1.08)  # favorites run more
        elif row["stat"] in PASS_STATS:
            f *= min(max(1 + .006 * sp, .95), 1.05)  # underdogs throw more
    og = ctx.get("opp_goalie")
    if og and row["stat"] in NHL_SCORING:
        ratio = (1 - og["sv"]) / (1 - og["lg_sv"])
        f *= min(max(1 + NHL_SCORING[row["stat"]] * (ratio - 1), .85), 1.15)
    osp = ctx.get("opp_sp")
    if osp and osp.get("bf") and row["stat"] in MLB_HIT_STATS:
        w = osp["bf"] / (osp["bf"] + 150)  # shrink small samples toward league average
        if row["stat"] == "K" and osp.get("k_pct") is not None:
            kp = w * osp["k_pct"] + (1 - w) * .225
            f *= min(max(1 + .6 * (kp / .225 - 1), .85), 1.15)
        elif row["stat"] != "K" and osp.get("whip"):
            wh = w * osp["whip"] + (1 - w) * 1.28
            f *= min(max(1 + .5 * (wh / 1.28 - 1), .88), 1.12)
    sn = ctx.get("snaps")
    if sn and sn.get("season"):
        f *= min(max(1 + .5 * (sn["l3"] / sn["season"] - 1), .88), 1.12)
    mu = base * f if row["stat"] == "PM" else max(base * f, .01)
    if mean(series) < 6 and min(series) >= 0 and row["stat"] != "PM":
        p = p_over_nb(mu, count_var(series, mu), row["line"])
    else:
        sd = max(statistics.pstdev(series), 1.0)
        p = p_over_normal(mu, sd, row["line"])
    ctx["proj"], ctx["p_model"], ctx["proj_kind"] = round(mu, 1), min(max(p, .02), .98), "usage"


def nearby_book_p(row: dict, ctx: dict, series: list) -> dict | None:
    """Translate the books' no-vig over % at their line to the DFS line, using the player's spread of outcomes."""
    line, cl, fo = row["line"], row["cons_line"], row["fair_over"]
    if line is None or cl is None or fo is None or line == cl:
        return None
    if max(line, cl) < 3 or abs(line - cl) > .15 * max(line, cl):
        return None
    sd = ctx.get("_sd") or (statistics.pstdev(series) if len(series) >= 5 else math.sqrt(max(mean(series, 1), 1)) + 1)
    sd = max(sd, 1.0)
    nd = statistics.NormalDist()
    p0 = min(max(fo / 100, .02), .98)
    mu = math.floor(cl) + .5 + sd * nd.inv_cdf(p0)
    p = 1 - nd.cdf((math.floor(line) + .5 - mu) / sd)
    p = .5 + (p - .5) * .9  # a little less trust than a quote at the exact line
    return {"p": round(100 * p, 1), "from": cl, "books": row["n_books"]}


# ---------------------------------------------------------------- "why this pick"
def explain(row: dict, ctx: dict) -> list[str]:
    pk = row.get("pick")
    if not pk or row["line"] is None:
        return []
    side, line, stat = pk["side"], row["line"], row["stat"].replace("_", " ")
    word = "over" if side == "O" else "under"
    out = []
    bp = row["fair_at_pp"] if row["pp"] is not None and row["fair_at_pp"] is not None else (
        (row.get("book_adj") or {}).get("p") if row.get("book_adj") else (
            row["fair_over"] if row["line"] == row["cons_line"] else None))
    if bp is not None:
        sp = bp if side == "O" else 100 - bp
        nb = row.get("n_books") or 0
        out.append(f"Books lean {word} {sp:.0f}%" + (f" ({nb} book{'s' if nb != 1 else ''})" if nb else ""))
    if row.get("gap") and abs(row["gap"]) >= 1:
        out.append(f"Books' line is {row['cons_line']}, {abs(row['gap']):g} {'above' if row['gap'] > 0 else 'below'} PrizePicks")
    t = row.get("pp_trend") or {}
    if t.get("open") is not None and row["pp"] is not None and t["open"] != row["pp"] and t.get("n", 0) >= 1000:
        out.append(f"PrizePicks {'raised' if row['pp'] > t['open'] else 'lowered'} it from {t['open']} "
                   f"({t['n']:,} entries so far), a sign most players took {'More' if row['pp'] > t['open'] else 'Less'}")
    if ctx.get("proj") is not None:
        out.append(f"Projects {ctx['proj']} {stat} vs {line}" + (f" in {ctx['exp_min']} min" if ctx.get("exp_min") else ""))
    h = row.get("l10")
    if h and h["n"] >= 5:
        k = h["hits"] if side == "O" else h["n"] - h["hits"]
        out.append(f"Went {word} in {k} of last {h['n']}")
    w = ctx.get("without")
    if w and w["n"] >= 3:
        out.append(f"Averaged {w['avg']} {stat} in {w['n']} games without {', '.join(ctx.get('out_teammates', [])[:2])}")
    d = row.get("dvp")
    if d and row.get("pos_group") and d.get("lg"):
        ratio = d["allowed"] / d["lg"]
        if (side == "O" and ratio >= 1.08) or (side == "U" and ratio <= .92):
            grp = {"G": "guards", "F": "forwards", "C": "centers", "D": "defensemen"}.get(row["pos_group"], row["pos_group"] + "s")
            out.append(f"{row['opp']} allows {'more' if ratio > 1 else 'less'} {stat} to {grp} than most "
                       f"({d['allowed']}/g vs {d['lg']} avg)")
    og = ctx.get("opp_goalie")
    if og and row["stat"] in NHL_SCORING and og.get("raw_sv") is not None:
        weak = og["sv"] < og["lg_sv"]
        if (side == "O") == weak and abs(og["sv"] - og["lg_sv"]) >= .004:
            out.append(f"Likely faces {og['name']} ({og['raw_sv']:.3f} save % in his last {og['n']} starts, league {og['lg_sv']:.3f})")
    osp = ctx.get("opp_sp")
    if osp and row["stat"] in MLB_HIT_STATS and osp.get("whip"):
        out.append(f"Faces {osp['name']} ({osp['era']} ERA, {osp['whip']} WHIP, {100 * (osp.get('k_pct') or 0):.0f}% K)")
    for f in ctx.get("flags", []):
        if f["k"] in ("warn", "out") or f["t"].startswith(("High total", "Low total", "Snaps", "Targets", "Up to", "Down to")):
            out.append(f["t"])
    return out[:5]


def mark_popular(rows: list[dict]) -> list[dict]:
    """Rank PrizePicks popularity (how many entries include the line; PrizePicks doesn't say which side)."""
    counts = sorted(r["pp_trend"]["n"] for r in rows if r.get("pp_trend") and r["pp"] is not None)
    if len(counts) < 10:
        return rows
    for r in rows:
        t = r.get("pp_trend")
        if not t or r["pp"] is None:
            continue
        t["pct"] = round(100 * sum(1 for c in counts if c <= t["n"]) / len(counts))
        if t["pct"] >= 90:
            r["ctx"].setdefault("flags", []).append(
                {"t": f"Popular: {t['n']} picks" + (f", +{t['h1']} in 1h" if t["h1"] >= 10 else ""), "k": "info"})
        if t.get("open") is not None and t["open"] != r["pp"]:
            r["ctx"].setdefault("flags", []).append({"t": f"PrizePicks moved {t['open']} → {r['pp']}", "k": "info"})
    return rows


# ---------------------------------------------------------------- NHL goaltending
NHL_SCORING = {"G": .6, "A": .4, "PTS": .45, "PPP": .4}


MLB_HIT_STATS = {"H", "TB", "HR", "HRR", "R", "RBI", "K"}


def nhl_goalies(roster: dict) -> dict:
    """team -> likely starter (most starts in the team's last 5 games) and his save % (last 15 starts,
    pulled toward league average by 300 shots). Starters are not confirmed until near game time."""
    by_id = {v["id"]: v["name"] for v in roster.values()}
    starts: dict[str, list] = {}  # team -> [(eid, goalie_id, saves, ga)]
    tot_sv = tot_sh = 0.0
    for eid, box in sorted(BOXES.get("nhl", {}).items()):
        teams = list(box)
        if len(teams) != 2:
            continue
        for t, o in ((teams[0], teams[1]), (teams[1], teams[0])):
            gs = [r for r in box[t] if r["pos"] == "G" and not r["dnp"] and (r["v"].get("TOI") or 0) > 0]
            if not gs:
                continue
            g = max(gs, key=lambda r: r["v"].get("TOI") or 0)
            ga = sum(r["v"].get("G") or 0 for r in box[o])
            sv = sum(r["v"].get("SAVES") or 0 for r in gs)
            starts.setdefault(t, []).append((eid, g["id"], g["v"].get("SAVES") or 0, ga if len(gs) == 1 else None))
            tot_sv += sv
            tot_sh += sv + ga
    if not tot_sh:
        return {}
    lg = tot_sv / tot_sh
    out = {}
    for t, rows in starts.items():
        last5 = [r[1] for r in rows[-5:]]
        gid = max(set(last5), key=last5.count)
        mine = [r for r in rows if r[1] == gid and r[3] is not None][-15:]
        sv = sum(r[2] for r in mine)
        sh = sv + sum(r[3] for r in mine)
        out[t] = {"name": by_id.get(gid, "their goalie"), "starts5": last5.count(gid), "n": len(mine),
                  "sv": round((sv + 300 * lg) / (sh + 300), 4), "raw_sv": round(sv / sh, 3) if sh else None,
                  "lg_sv": round(lg, 4)}
    return out


# ---------------------------------------------------------------- calibration: make the percentages mean what they say
CALIB_BINS = [.5 + .025 * i for i in range(21)]  # bin edges .50 ... 1.00


def fit_calib(pairs: list[tuple[float, bool]], prior: float = 60) -> list[list[float]] | None:
    """Isotonic fit of hit rate on stated confidence, each bin pulled toward 'as stated' by `prior` pseudo-picks."""
    if len(pairs) < 100:
        return None
    pts = []
    for lo, hi in zip(CALIB_BINS, CALIB_BINS[1:]):
        b = [y for c, y in pairs if lo <= c < hi or (hi == 1 and c == 1)]
        mid = (lo + hi) / 2
        pts.append([mid, (sum(b) + prior * mid) / (len(b) + prior), len(b) + prior])
    # pool adjacent violators: fitted hit rate never falls as stated confidence rises
    blocks = [[p[1] * p[2], p[2], [p[0]]] for p in pts]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1]:
            a, b = blocks[i], blocks.pop(i + 1)
            a[0] += b[0]; a[1] += b[1]; a[2] += b[2]
            i = max(i - 1, 0)
        else:
            i += 1
    out = []
    for tot, w, mids in blocks:
        for m in mids:
            out.append([round(m, 4), round(max(.5, min(tot / w, m + .02)), 4)])  # never more confident than stated (+2)
    return out


def calib_p(calib: dict, kind: str, c: float) -> float:
    curve = (calib or {}).get(kind)
    if not curve:
        return c
    if c >= curve[-1][0]:
        return curve[-1][1]
    if c <= curve[0][0]:
        lo, hi = [.5, .5], curve[0]
    else:
        k = next(i for i in range(len(curve) - 1) if curve[i][0] <= c <= curve[i + 1][0])
        lo, hi = curve[k], curve[k + 1]
    t = (c - lo[0]) / (hi[0] - lo[0]) if hi[0] > lo[0] else 0
    return lo[1] + t * (hi[1] - lo[1])


_calib_cache: dict = {}


def load_calib(sport: str) -> dict:
    path = sdir(sport) / "calib.json"
    m = path.stat().st_mtime if path.exists() else 0
    if _calib_cache.get(sport, (None,))[0] != m:
        _calib_cache[sport] = (m, read_json(path, {}) or {})
    return _calib_cache[sport][1]


def apply_calib(pk: dict | None, calib: dict) -> dict | None:
    if not pk:
        return pk
    kind = "books" if "books" in pk["src"] else "nobooks"
    pk["p_raw"] = pk["p"]
    pk["p"] = round(100 * calib_p(calib, kind, pk["p"] / 100), 1)
    return pk

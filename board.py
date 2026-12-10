"""Builds the board: every line with its pick, projection and context."""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timedelta, timezone

import httpx

from core import UA, mean, norm_name, read_json, sdir, sport_cfg
from feeds import BOXES, _season_status, aggregate, ensure_season, get_injuries, get_logs, get_roster, load_boxes, merge_box_stats, merge_pp, summarize
from grading import record_picks
from model import alt_probs, apply_calib, apply_env, apply_rest, env_lookup, explain, game_env, generic_proj, hit_rate, is_out, line_shop, load_calib, load_weights, mark_popular, nearby_book_p, nhl_goalies, parse_ts, pick, player_context
from sources import mlb_lineups, mlb_pitcher, soccer_lineups, nfl_depth, nfl_snaps, nfl_usage, nfl_weather
from sports import SPORTS


# ---------------------------------------------------------------- board
_board_locks: dict[str, asyncio.Lock] = {}


LAST_ROWS: dict[str, list] = {}


async def build_board(sport: str) -> dict:
    cfg = sport_cfg(sport)
    props = aggregate(sport, read_json(sdir(sport) / "props_raw.json", []))
    merge_pp(sport, props)
    lock = _board_locks.setdefault(sport, asyncio.Lock())
    async with lock, httpx.AsyncClient(timeout=20, headers=UA) as client:
        roster = await get_roster(client, sport)
        injuries = await get_injuries(client, sport)
        sem = asyncio.Semaphore(8)
        players = {p["player"] for p in props.values()}
        ids = {pl: roster[norm_name(pl)]["id"] for pl in players if norm_name(pl) in roster}
        logs = dict(zip(ids, await asyncio.gather(*(get_logs(client, sem, sport, i) for i in ids.values()))))
        snaps = await nfl_snaps(client, cfg.get("season_year", date.today().year), norm_name) if sport == "nfl" else {}
        usage = nfl_usage(cfg.get("season_year", date.today().year), norm_name) if sport == "nfl" else {}
        depth = nfl_depth(cfg.get("season_year", date.today().year)) if sport == "nfl" else {}
        lineups, sp_stats = {}, {}
        if cfg.get("soccer"):
            days = sorted({(parse_ts(p["start"])).date().isoformat() for p in props.values()
                           if parse_ts(p["start"]) < datetime.now(timezone.utc) + timedelta(days=4)})
            lineups["xi"] = await soccer_lineups(client, cfg["espn"], days, norm_name)
        if sport == "mlb":
            for day in {(parse_ts(p["start"]) - timedelta(hours=5)).date().isoformat() for p in props.values()}:
                lineups[day] = await mlb_lineups(client, day, norm_name)
            sp_ids = {x["id"] for lu_ in lineups.values() for x in (lu_.get("__opp_sp__") or {}).values()}
            yr = cfg.get("season_year", date.today().year)
            sp_stats = dict(zip(sp_ids, await asyncio.gather(*(mlb_pitcher(client, i, yr) for i in sp_ids))))

    ensure_season(sport)
    load_boxes(sport)
    goalies = nhl_goalies(roster) if sport == "nhl" else {}
    dvp = (read_json(sdir(sport) / "dvp.json", {}) or {}).get("teams", {})
    team_abbr = {v["team"]: v["team_abbr"] for v in roster.values()}

    # Key players per team (by box-score averages), and which of them are out tonight.
    avg_by_id: dict[str, dict] = {}
    for box in BOXES.get(sport, {}).values():
        for rows in box.values():
            for r in rows:
                if not r["dnp"]:
                    a = avg_by_id.setdefault(r["id"], {"n": 0, "sum": {}})
                    a["n"] += 1
                    for k, v in r["v"].items():
                        a["sum"][k] = a["sum"].get(k, 0) + v
    key_out: dict[str, list[dict]] = {}
    for nm, inj in injuries.items():
        info = roster.get(nm)
        if not info or not is_out(cfg, inj):
            continue
        a = avg_by_id.get(info["id"])
        if a and a["n"] >= 3 and cfg["key_teammate"]({k: s / a["n"] for k, s in a["sum"].items()}):
            key_out.setdefault(info["team_abbr"], []).append({"id": info["id"], "name": info["name"]})

    env_by_team, lg_total = game_env(sport)
    weights = load_weights(sport)
    calib = load_calib(sport)
    weather: dict[tuple, dict | None] = {}
    if sport == "nfl":
        kick = {(team_abbr.get(p["home"], ""), p["start"]) for p in props.values() if p["home"]}
        async with httpx.AsyncClient(timeout=20, headers=UA) as client:
            for k in kick:
                weather[k] = await nfl_weather(client, *k)
    rows, unmatched = [], set()
    for p in props.values():
        s = summarize(p)
        nm = norm_name(p["player"])
        info = roster.get(nm)
        if not info:
            unmatched.add(p["player"])
        team = info["team"] if info else None
        opp_full = p["away"] if team == p["home"] else p["home"] if team == p["away"] else None
        line = next((x for x in (s["pp"], s["ud"], s["cons_line"]) if x is not None), None)
        games = [g for g in logs.get(p["player"], []) if not g["post"] and cfg["played"](g["v"])]
        if info:
            merge_box_stats(sport, info["id"], games)
        series = [g["v"].get(p["stat"], 0) for g in games]
        opp = team_abbr.get(opp_full or "", "") or p.get("pp_opp") or ""
        h2h = [v for g, v in zip(games, series) if g["opp"] == opp]
        has = line is not None
        inj = injuries.get(nm)
        pos_g = cfg["pos"](info["pos"]) if info else None
        teammates_out = [t for t in key_out.get(info["team_abbr"], []) if t["id"] != info["id"]] if info else []
        ctx = player_context(sport, info, games, p["stat"], line, teammates_out) if info else {"flags": []}
        if info and sport == "nfl":
            sn = snaps.get(f'{nm}|{info["team_abbr"]}')
            if sn:
                ctx["snaps"] = sn
                if sn["weeks"] >= 3 and sn["l3"] - sn["season"] >= 10:
                    ctx["flags"].append({"t": f"Snaps ↑ {sn['l3']}%", "k": "up"})
                elif sn["weeks"] >= 3 and sn["l3"] - sn["season"] <= -10:
                    ctx["flags"].append({"t": f"Snaps ↓ {sn['l3']}%", "k": "down"})
                if sn["weeks"] >= 3 and abs(sn["l3"] - sn["season"]) >= 15:
                    ctx["mismatch"] = True  # role changed: lean less on season-long history
            us = usage.get(f'{nm}|{info["team_abbr"]}')
            if us:
                ctx["usage"] = us
                if us["ts_l3"] is not None and us["ts_season"] is not None and us["games"] >= 4:
                    if us["ts_l3"] - us["ts_season"] >= 7:
                        ctx["flags"].append({"t": f"Targets ↑ {us['ts_l3']:.0f}%", "k": "up"})
                    elif us["ts_l3"] - us["ts_season"] <= -7:
                        ctx["flags"].append({"t": f"Targets ↓ {us['ts_l3']:.0f}%", "k": "down"})
            dc = depth.get(str(info["id"]))
            if dc:
                ctx["depth"] = dc
                if dc["prev"] and dc["rank"] < dc["prev"]:
                    ctx["flags"].append({"t": f"Up to {dc['pos']}{dc['rank']}", "k": "up"})
                elif dc["prev"] and dc["rank"] > dc["prev"]:
                    ctx["flags"].append({"t": f"Down to {dc['pos']}{dc['rank']}", "k": "down"})
            w = weather.get((team_abbr.get(p["home"] or "", ""), p["start"]))
            if w:
                ctx["weather"] = w
                if w["wind"] >= 15 or w["gust"] >= 30:
                    ctx["flags"].append({"t": f"Wind {w['wind']} mph" if w["wind"] >= 15 else f"Gusts {w['gust']} mph",
                                         "k": "warn"})
                if w["snow"] >= .05:
                    ctx["flags"].append({"t": "Snow", "k": "warn"})
                elif w["rain"] >= .08:
                    ctx["flags"].append({"t": "Rain", "k": "info"})
        if info and cfg.get("soccer"):
            xi = lineups.get("xi") or {}
            e = xi.get(nm)
            if info["team"] in xi.get("__posted__", []):
                if e and e["starter"]:
                    ctx["flags"].append({"t": "Starting", "k": "up"})
                elif not inj:
                    inj = {"status": "Bench" if e else "Out", "return": None, "updated": None,
                           "detail": "On the bench: a late sub plays few minutes" if e else "Not in the matchday squad"}
            elif parse_ts(p["start"]) - datetime.now(timezone.utc) < timedelta(hours=2):
                ctx["flags"].append({"t": "Lineup not out yet", "k": "info"})
        if info and sport == "mlb":
            lu = lineups.get((parse_ts(p["start"]) - timedelta(hours=5)).date().isoformat()) or {}
            e = lu.get(nm) or {}
            pitcher = info["pos"] in ("SP", "RP", "P")
            if pitcher:
                if e.get("probable"):
                    ctx["flags"].append({"t": "Probable SP", "k": "info"})
                elif len(lu) > 1:
                    ctx["flags"].append({"t": "Not listed to start", "k": "warn"})
            if not pitcher:
                osp = (lu.get("__opp_sp__") or {}).get(info["team"])
                if osp and sp_stats.get(osp["id"]):
                    ctx["opp_sp"] = {"name": osp["name"], **sp_stats[osp["id"]]}
            if pitcher:
                pass
            elif e.get("order"):
                ctx["order"] = e["order"]
                ctx["opp_pitcher"] = e.get("opp_pitcher")
                ctx["flags"].append({"t": f"Batting {e['order']}", "k": "up" if e["order"] <= 5 else "info"})
            elif info["team"] in lu.get("__posted__", []) and not inj:
                inj = {"status": "Out", "detail": "Not in the posted starting lineup", "return": None, "updated": None}
        if inj:
            ctx["flags"].insert(0, {"t": inj["status"].upper(), "k": "out" if is_out(cfg, inj) else "warn"})
        if teammates_out:
            ctx["flags"].append({"t": f"{len(teammates_out)} teammate{'s' if len(teammates_out) > 1 else ''} out",
                                 "k": "info"})
        avg_season = mean(series)
        lo_b, hi_b = cfg.get("mismatch_band", (.6, 1.5))
        avg_l5 = mean(series[:5]) if series else 0
        if has and series and len(series) >= 3 and line >= 1 and (
                avg_season == 0 or not lo_b <= line / avg_season <= hi_b
                or (cfg.get("mismatch_band") and avg_l5 and not lo_b <= line / avg_l5 <= hi_b)):
            ctx["mismatch"] = True
            ctx["flags"].append({"t": "Role change?", "k": "warn"})
        if p["home"]:
            game = f'{team_abbr.get(p["away"], p["away"])} @ {team_abbr.get(p["home"], p["home"])}'
        else:
            game = f'{p.get("pp_team", "")} vs {p.get("pp_opp", "")}'
        row = {
            **s,
            "id": f'{p["event_id"]}|{p["player"]}|{p["stat"]}',
            "player": p["player"], "stat": p["stat"], "start": p["start"], "game": game,
            "team": info["team_abbr"] if info else p.get("pp_team", ""), "pos": info["pos"] if info else "",
            "opp": opp, "espn_id": info["id"] if info else None,
            "headshot": info.get("headshot") if info else None,
            "injury": inj, "out": is_out(cfg, inj), "pos_group": pos_g,
            "dvp": dvp.get(opp, {}).get(pos_g, {}).get(p["stat"]) if pos_g else None,
            "line": line,
            "avg10": round(mean(series[:10]), 1) if series else None,
            "l5": hit_rate(series[:5], line) if has else None,
            "l10": hit_rate(series[:10], line) if has else None,
            "l20": hit_rate(series[:20], line) if has else None,
            "season": hit_rate(series, line) if has else None,
            "h2h": hit_rate(h2h, line) if has else None,
            "ctx": {k: v for k, v in ctx.items() if k != "p_model"},
            "books": sorted(p["books"], key=lambda b: (b["line"], b["book"])),
        }
        apply_rest(sport, row, ctx, games)
        apply_env(sport, row, ctx, env_lookup(env_by_team, team), lg_total, series)
        if goalies.get(opp):
            ctx["opp_goalie"] = goalies[opp]
        generic_proj(sport, row, ctx, series, lg_total)
        # Book odds count at the same line the hit rates use, or translated from a nearby line.
        book_p = row["fair_at_pp"] if row["pp"] is not None else (
            row["fair_over"] if row["line"] == row["cons_line"] else None)
        adj = None
        if book_p is None:
            adj = nearby_book_p(row, ctx, series)
            book_p = adj and adj["p"]
        row["book_adj"] = adj
        row["pick"] = apply_calib(pick(book_p, row["l5"], row["l10"], row["season"], ctx, inj, cfg, weights), calib)
        row["shop"] = line_shop(row)
        row["gap"] = (round(row["cons_line"] - row["pp"], 1)
                      if row["pp"] is not None and row["cons_line"] is not None and row["n_books"] >= 2 else None)
        row["why"] = explain(row, ctx)
        alt_probs(row, ctx, series)
        if adj and row["pick"]:
            row["pick"]["src"] = row["pick"]["src"].replace("books", "books~")
        row["ctx"] = {k: v for k, v in ctx.items() if k != "p_model" and not k.startswith("_")}
        rows.append(row)
    rows.sort(key=lambda r: (r["start"], r["player"], r["stat"]))
    record_picks(sport, rows)
    LAST_ROWS[sport] = rows
    dvp_file = read_json(sdir(sport) / "dvp.json", {}) or {}

    def with_latest_credits(name: str) -> dict:
        # Credits are per account, not per sport: report the most recent count from any sport.
        mine = read_json(sdir(sport) / name, {}) or {}
        metas = [read_json(sdir(s) / name, {}) or {} for s in SPORTS]
        latest = max(metas, key=lambda m: m.get("fetched_ts") or 0)
        if latest.get("credits_remaining") is not None:
            mine = {**mine, "credits_remaining": latest["credits_remaining"]}
        return mine

    return {
        "sport": sport, "rows": mark_popular(rows), "unmatched": sorted(unmatched),
        "meta": with_latest_credits("props_meta.json"),
        "pp_meta": with_latest_credits("pp_meta.json"),
        "season_meta": {**_season_status.get(sport, {}), "built_at": dvp_file.get("built_at"),
                        "games": dvp_file.get("games")},
        "note": cfg["offseason_note"],
    }

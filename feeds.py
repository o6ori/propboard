"""Data in: ESPN rosters, injuries, game logs and box scores (free); ParlayAPI and PrizePicks lines (paid)."""

from __future__ import annotations

import asyncio
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi import HTTPException

from core import DATA, ESPN_LOG, ESPN_SITE, INJURY_TTL, LOG_TTL, MIN_REFRESH_SECONDS, PARLAY_KEY, PL_KEY, PP_KEY, ROSTER_TTL, SEASON_TTL, UA, clean_player, devig, fresh, latest_credits, mean, norm_name, now_iso, read_json, sdir, sport_cfg, write_json
from sports import SPORTS, norm_label


# ---------------------------------------------------------------- ESPN rosters / injuries / logs (free)
async def get_roster(client: httpx.AsyncClient, sport: str) -> dict:
    """norm name -> {id, name, team, team_abbr, pos, headshot}. Cached for a day."""
    cfg, path = SPORTS[sport], sdir(sport) / "roster.json"
    if fresh(path, ROSTER_TTL):
        return read_json(path)
    base = ESPN_SITE.format(path=cfg["espn"])
    teams = (await client.get(f"{base}/teams", params=cfg.get("teams_params") or {})).json()
    teams = [t["team"] for t in teams["sports"][0]["leagues"][0]["teams"]]

    async def one(t):
        try:
            r = await client.get(f"{base}/teams/{t['id']}/roster")
            athletes = r.json().get("athletes", [])
        except (httpx.HTTPError, ValueError):
            athletes = []
        if athletes and "items" in athletes[0]:  # NFL/MLB group by position unit
            athletes = [a for grp in athletes for a in grp.get("items", [])]
        return t, athletes

    sem = asyncio.Semaphore(20)

    async def limited(t):
        async with sem:
            return await one(t)

    out = {}
    for t, athletes in await asyncio.gather(*(limited(t) for t in teams)):
        for a in athletes:
            out[norm_name(a["fullName"])] = {
                "id": a["id"], "name": a["fullName"], "team": t["displayName"],
                "team_abbr": t["abbreviation"], "pos": (a.get("position") or {}).get("abbreviation", ""),
                "headshot": (a.get("headshot") or {}).get("href"),
            }
    if out:
        write_json(path, out)
    return out or read_json(path, {})


async def get_injuries(client: httpx.AsyncClient, sport: str) -> dict:
    path = sdir(sport) / "injuries.json"
    if fresh(path, INJURY_TTL):
        return read_json(path, {})
    out = {}
    try:
        d = (await client.get(f"{ESPN_SITE.format(path=SPORTS[sport]['espn'])}/injuries")).json()
        for team in d.get("injuries", []):
            for inj in team.get("injuries", []):
                name = (inj.get("athlete") or {}).get("displayName")
                if name and inj.get("status", "").lower() not in ("active", ""):  # NFL lists cleared players
                    det = inj.get("details") or {}
                    out[norm_name(name)] = {
                        "status": inj.get("status", ""),
                        "detail": inj.get("shortComment") or inj.get("longComment") or "",
                        "return": det.get("returnDate"),
                        "updated": inj.get("date"),
                    }
        write_json(path, out)
    except (httpx.HTTPError, ValueError):
        out = read_json(path, {})
    return out


def parse_gamelog(d: dict, calc) -> list[dict]:
    names = d.get("names", [])
    games, seen = [], set()
    for st in d.get("seasonTypes", []):
        label = st.get("displayName", "")
        if "Preseason" in label or "Spring" in label:
            continue
        for cat in st.get("categories", []):
            for ev in cat.get("events", []) or []:
                eid = ev["eventId"]
                if eid in seen or eid not in d.get("events", {}):
                    continue
                seen.add(eid)
                raw = {}
                for n, v in zip(names, ev["stats"]):
                    parts_n, parts_v = n.split("-"), str(v).split("-")
                    if len(parts_n) > 1 and len(parts_n) == len(parts_v):
                        pairs = zip(parts_n, parts_v)
                    else:
                        pairs = [(n, v)]
                    for kn, kv in pairs:
                        try:
                            raw[kn] = float(kv)
                        except ValueError:
                            pass
                meta = d["events"][eid]
                games.append({
                    "eid": eid, "date": meta["gameDate"][:10], "opp": meta["opponent"]["abbreviation"],
                    "home": meta.get("atVs") == "vs", "result": meta.get("gameResult", ""),
                    "post": "Postseason" in label, "v": calc(raw),
                })
    games.sort(key=lambda g: g["date"], reverse=True)
    return games


async def get_logs(client: httpx.AsyncClient, sem: asyncio.Semaphore, sport: str, athlete_id: str,
                   min_ts: float = 0) -> list[dict]:
    cfg, path = SPORTS[sport], sdir(sport, "logs") / f"{athlete_id}.json"
    if cfg.get("q1"):
        await ensure_q1(client)
        return q1_logs(str(athlete_id))
    if fresh(path, LOG_TTL) and path.stat().st_mtime >= min_ts:
        return read_json(path, [])
    async with sem:
        try:
            r = await client.get(ESPN_LOG.format(path=cfg["espn"], id=athlete_id))
            r.raise_for_status()
            games = parse_gamelog(r.json(), cfg["calc"])
        except (httpx.HTTPError, ValueError, KeyError):
            return read_json(path, [])
    write_json(path, games)
    return games


def merge_box_stats(sport: str, pid: str, games: list[dict]) -> None:
    """Fill stats ESPN game logs leave out (NHL hits, blocks, faceoffs, ice time) from cached box scores."""
    keys = SPORTS[sport].get("box_stats")
    if not keys:
        return
    boxes = BOXES.get(sport) or load_boxes(sport)
    for g in games:
        box = boxes.get(g["eid"]) or read_json(sdir(sport, "box") / f'{g["eid"]}.json')
        if not box:
            continue
        row = next((r for rows in box.values() for r in rows if str(r["id"]) == str(pid)), None)
        if row:
            for k in keys:
                g["v"][k] = row["v"].get(k, 0)


async def ensure_box(sport: str, eid: str) -> None:
    if not SPORTS[sport].get("box") or (sdir(sport, "box") / f"{eid}.json").exists():
        return
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        box = await get_box(client, asyncio.Semaphore(1), sport, eid, {})
    if box:
        BOXES.setdefault(sport, {})[eid] = box


# ---------------------------------------------------------------- season box scores -> DvP, roles, teammates (free)
BOXES: dict[str, dict[str, dict]] = {}  # sport -> eid -> {team: [rows]}


_season_tasks: dict[str, asyncio.Task] = {}


_season_status: dict[str, dict] = {}


async def season_event_ids(client: httpx.AsyncClient, sport: str) -> list[str]:
    cfg = SPORTS[sport]
    base = ESPN_SITE.format(path=cfg["espn"])
    ids: list[str] = []
    if cfg["schedule"] == "daily":
        day, today = date.fromisoformat(cfg["season_start"]), datetime.now(timezone.utc).date()
        while day < today:
            ymd = day.strftime("%Y%m%d")
            path = sdir(sport, "sb") / f"{ymd}.json"
            data = read_json(path) if day < today - timedelta(days=1) else None  # settled days cached forever
            if data is None:
                try:
                    r = await client.get(f"{base}/scoreboard", params={"dates": ymd})
                    r.raise_for_status()
                    data = [{"id": e["id"], "type": e["season"]["type"], "done": e["status"]["type"]["completed"]}
                            for e in r.json().get("events", [])]
                    write_json(path, data)
                except (httpx.HTTPError, ValueError, KeyError):
                    data = []
            ids += [e["id"] for e in data if e["type"] == 2 and e["done"]]
            day += timedelta(days=1)
    elif cfg["schedule"] == "weekly":
        for week in range(1, cfg["weeks"] + 1):
            path = sdir(sport, "sb") / f"w{week}.json"
            data = read_json(path)
            if data is None or not all(e["done"] for e in data):
                try:
                    r = await client.get(f"{base}/scoreboard",
                                         params={"seasontype": 2, "week": week, "dates": cfg["season_year"]})
                    r.raise_for_status()
                    data = [{"id": e["id"], "type": 2, "done": e["status"]["type"]["completed"]}
                            for e in r.json().get("events", [])]
                    if data and all(e["done"] for e in data):
                        write_json(path, data)
                except (httpx.HTTPError, ValueError, KeyError):
                    data = []
            ids += [e["id"] for e in data if e["done"]]
            if data and not any(e["done"] for e in data):
                break  # future weeks
    return ids


async def get_box(client, sem, sport: str, eid: str, id_pos: dict) -> dict | None:
    path = sdir(sport, "box") / f"{eid}.json"
    cached = read_json(path)
    if cached is not None:
        return cached
    async with sem:
        try:
            r = await client.get(f"{ESPN_SITE.format(path=SPORTS[sport]['espn'])}/summary", params={"event": eid})
            r.raise_for_status()
            teams = SPORTS[sport]["box"](r.json(), id_pos)
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError):
            return None
    if len(teams) == 2:
        write_json(path, teams)
    return teams


def load_boxes(sport: str) -> dict:
    if sport not in BOXES:
        BOXES[sport] = {p.stem: read_json(p) for p in sdir(sport, "box").glob("*.json")}
    return BOXES[sport]


async def build_season(sport: str) -> None:
    """Fetch every finished game's box score, then rank defense vs position."""
    cfg = SPORTS[sport]
    st = _season_status.setdefault(sport, {})
    st.update(state="running", done=0, total=0)
    try:
        async with httpx.AsyncClient(timeout=20, headers=UA) as client:
            roster = await get_roster(client, sport)
            id_pos = {v["id"]: v["pos"] for v in roster.values()}
            ids = await season_event_ids(client, sport)
            st["total"] = len(ids)
            sem = asyncio.Semaphore(8)

            async def one(eid):
                box = await get_box(client, sem, sport, eid, id_pos)
                st["done"] += 1
                return eid, box

            boxes = {eid: b for eid, b in await asyncio.gather(*(one(i) for i in ids)) if b}
        BOXES[sport] = boxes

        allowed: dict[str, dict[str, dict[str, float]]] = {}
        games: dict[str, int] = {}
        stat_keys = [k for k, _ in cfg["stats"]]
        for box in boxes.values():
            if len(box) != 2:
                continue
            (ta, ra), (tb, rb) = box.items()
            for defense, offense_rows in ((ta, rb), (tb, ra)):
                games[defense] = games.get(defense, 0) + 1
                for row in offense_rows:
                    if row["dnp"] or not row["pos"]:
                        continue
                    g = allowed.setdefault(defense, {}).setdefault(row["pos"], {})
                    for k in stat_keys:
                        g[k] = g.get(k, 0.0) + row["v"].get(k, 0.0)
        table: dict = {}
        for pos in cfg["dvp_positions"]:
            for k in stat_keys:
                per = {t: allowed.get(t, {}).get(pos, {}).get(k, 0.0) / games[t] for t in games}
                lg = mean(per.values(), 0)
                for rank, team in enumerate(sorted(per, key=per.get), 1):  # fewest allowed first
                    table.setdefault(team, {}).setdefault(pos, {})[k] = {
                        "rank": rank, "allowed": round(per[team], 1), "lg": round(lg, 1), "games": games[team]}
        write_json(sdir(sport) / "dvp.json", {"built_at": now_iso(), "games": len(boxes), "teams": table})
        st["state"] = "ready"
    except Exception as e:  # keep the board usable if ESPN hiccups
        st.update(state="error", error=str(e)[:200])


def ensure_season(sport: str) -> None:
    cfg = SPORTS[sport]
    if not cfg["box"] or fresh(sdir(sport) / "dvp.json", SEASON_TTL):
        return
    task = _season_tasks.get(sport)
    if task and not task.done():
        return
    _season_tasks[sport] = asyncio.create_task(build_season(sport))


# ---------------------------------------------------------------- NBA first-quarter stats from play-by-play
Q1_DIR = DATA / "nba1q" / "q1"


_q1_state = {"checked": 0.0, "index": None, "n": -1}


def _parse_q1(js: dict, box: dict) -> dict:
    comp = (js.get("header") or {}).get("competitions", [{}])[0]
    abbr = {c["team"]["id"]: c["team"]["abbreviation"] for c in comp.get("competitors", [])}
    home = next((c["team"]["abbreviation"] for c in comp.get("competitors", []) if c.get("homeAway") == "home"), None)
    players = {}
    for team, rows in box.items():
        for r in rows:
            if not r.get("dnp"):
                players[str(r["id"])] = {"team": team, "PTS": 0, "REB": 0, "AST": 0, "3PM": 0}
    for pl in js.get("plays", []):
        if (pl.get("period") or {}).get("number") != 1:
            continue
        ids = [str(x["athlete"]["id"]) for x in pl.get("participants", []) if x.get("athlete")]
        if not ids:
            continue
        typ, txt = (pl.get("type") or {}).get("text", "").lower(), pl.get("text", "").lower()
        if pl.get("scoringPlay") and pl.get("scoreValue"):
            if ids[0] in players:
                players[ids[0]]["PTS"] += pl["scoreValue"]
                players[ids[0]]["3PM"] += 1 if pl["scoreValue"] == 3 else 0
            if "assist" in txt and len(ids) > 1 and ids[1] in players:
                players[ids[1]]["AST"] += 1
        elif "rebound" in typ and ids[0] in players:
            players[ids[0]]["REB"] += 1
    for v in players.values():
        v["PRA"] = v["PTS"] + v["REB"] + v["AST"]
    return {"date": (comp.get("date") or "")[:10], "home": home, "teams": sorted(set(abbr.values())), "players": players}


async def ensure_q1(client: httpx.AsyncClient | None = None) -> None:
    """First-quarter lines for every finished NBA game we have a box score for (checked every 20 minutes)."""
    if time.time() - _q1_state["checked"] < 1200:
        return
    _q1_state["checked"] = time.time()
    ensure_season("nba")
    Q1_DIR.mkdir(parents=True, exist_ok=True)
    have = {f.stem for f in Q1_DIR.glob("*.json")}
    todo = [f for f in sdir("nba", "box").glob("*.json") if f.stem not in have]
    if not todo:
        return
    own = client is None
    client = client or httpx.AsyncClient(timeout=20, headers=UA)
    sem = asyncio.Semaphore(8)

    async def one(f):
        async with sem:
            try:
                r = await client.get(ESPN_SITE.format(path="basketball/nba") + "/summary", params={"event": f.stem})
                r.raise_for_status()
                js = r.json()
            except (httpx.HTTPError, ValueError):
                return
        if js.get("plays"):
            write_json(Q1_DIR / f"{f.stem}.json", _parse_q1(js, read_json(f, {}) or {}))
    try:
        await asyncio.gather(*(one(f) for f in todo))
    finally:
        if own:
            await client.aclose()


def q1_logs(athlete_id: str) -> list[dict]:
    files = sorted(Q1_DIR.glob("*.json")) if Q1_DIR.exists() else []
    if _q1_state["n"] != len(files):
        idx: dict[str, list] = {}
        for f in files:
            g = read_json(f, {}) or {}
            for aid, v in (g.get("players") or {}).items():
                opp = next((t for t in g.get("teams", []) if t != v["team"]), "")
                idx.setdefault(aid, []).append({
                    "eid": f.stem, "date": g.get("date", ""), "opp": opp, "home": g.get("home") == v["team"],
                    "result": "", "post": False, "v": {k: v[k] for k in ("PTS", "REB", "AST", "3PM", "PRA")}})
        for games in idx.values():
            games.sort(key=lambda x: x["date"], reverse=True)
        _q1_state.update(index=idx, n=len(files))
    return list((_q1_state["index"] or {}).get(athlete_id, []))


# ---------------------------------------------------------------- paid line sources
async def fetch_props(sport: str) -> dict:
    cfg = sport_cfg(sport)
    if not PARLAY_KEY:
        raise HTTPException(500, "PARLAY_API_KEY missing from .env")
    meta_path = sdir(sport) / "props_meta.json"
    meta = read_json(meta_path, {})
    if meta.get("fetched_ts") and time.time() - meta["fetched_ts"] < MIN_REFRESH_SECONDS:
        wait = int(MIN_REFRESH_SECONDS - (time.time() - meta["fetched_ts"]))
        raise HTTPException(429, f"{cfg['label']} lines were refreshed under 10 minutes ago. "
                                 f"Try again in {wait // 60 + 1} min.")
    if cfg.get("no_odds"):
        raise HTTPException(409, f"Sportsbooks don't post {cfg['label']} props in our feed, so no credits were spent. "
                                 "Use the PrizePicks refresh.")
    base = f"https://parlay-api.com/v1/sports/{cfg['parlay']}"
    async with httpx.AsyncClient(timeout=60) as client:
        cov = await client.get(f"{base}/props/coverage", headers={"X-API-Key": PARLAY_KEY})  # free
        if cov.status_code == 200 and not cov.json().get("fresh_bookmakers"):
            raise HTTPException(409, f"No books are posting {cfg['label']} props right now, so no credits were spent.")
        r = await client.get(f"{base}/props", headers={"X-API-Key": PARLAY_KEY}, params={
            "markets": ",".join(cfg["markets"]), "grouped": "true", "oddsFormat": "american", "limit": 10000})
        if r.status_code != 200:
            raise HTTPException(r.status_code, f"ParlayAPI error: {r.text[:300]}")
        write_json(sdir(sport) / "props_raw.json", r.json())
        # Spreads and totals for game environment (2 credits).
        g = await client.get(f"{base}/odds", headers={"X-API-Key": PARLAY_KEY}, params={
            "markets": "spreads,totals", "regions": "us", "oddsFormat": "american"})
        if g.status_code == 200:
            write_json(sdir(sport) / "games_raw.json", g.json())
            r = g
    meta = {"fetched_at": now_iso(), "fetched_ts": time.time(),
            "credits_remaining": int(r.headers.get("x-requests-remaining", -1))}
    write_json(meta_path, meta)
    return meta


def _pl_team_abbr(sport: str) -> dict:
    """Full team name -> ESPN abbreviation, from the cached roster (PropLine names teams in full)."""
    roster = read_json(sdir(sport if not SPORTS[sport].get("games_from") else SPORTS[sport]["games_from"]) / "roster.json", {}) or {}
    players = roster.get("players", roster) if isinstance(roster, dict) else {}
    return {v["team"]: v["team_abbr"] for v in players.values() if isinstance(v, dict) and v.get("team") and v.get("team_abbr")}


def _same_team(full: str | None, name: str | None) -> bool:
    """'Detroit Red Wings' vs 'Detroit Red Wings' / 'Detroit' / 'DET Red Wings'."""
    if not full or not name:
        return False
    if full == name or full.startswith(name + " "):
        return True
    a, b = full.split(), name.split()
    return len(b) >= 2 and len(a) >= 2 and a[-1] == b[-1] and (a[0][:3].upper() == b[0][:3].upper() or b[0].isupper())


def _pl_player_team(sport: str) -> dict:
    """Normalized player name -> full team name, from the cached roster."""
    roster = read_json(sdir(SPORTS[sport].get("games_from") or sport) / "roster.json", {}) or {}
    players = roster.get("players", roster) if isinstance(roster, dict) else {}
    return {norm_name(v["name"]): v["team"] for v in players.values() if isinstance(v, dict) and v.get("name") and v.get("team")}


async def fetch_pp_propline(sport: str, cfg: dict, meta_path: Path) -> dict:
    """PrizePicks standard lines via PropLine: one request per sport, rows shaped like the PrizePicks API's."""
    meta_credits_before = (read_json(meta_path, {}) or {}).get("credits_remaining")
    params = {"markets": ",".join(cfg["pl_markets"]), "bookmakers": "prizepicks"}
    if cfg.get("pl_period"):
        params["period"] = cfg["pl_period"]
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.get(f"https://api.prop-line.com/v1/sports/{cfg['pl_sport']}/odds", params=params,
                             headers={"X-API-Key": PL_KEY, "Accept-Encoding": "gzip"})
    if r.status_code != 200:
        raise HTTPException(r.status_code, f"PropLine error: {r.text[:300]}")
    abbr = _pl_team_abbr(sport)
    espn_names = {}
    if cfg.get("espn"):
        async with httpx.AsyncClient(timeout=30, headers=UA) as client:
            try:
                js = (await client.get(ESPN_SITE.format(path=cfg["espn"]) + "/teams", params=cfg.get("teams_params") or {})).json()
                espn_names = {t["team"]["id"]: t["team"]["displayName"] for t in js["sports"][0]["leagues"][0]["teams"]}
            except (httpx.HTTPError, ValueError, KeyError, IndexError):
                pass
    by_player = _pl_player_team(sport)  # some feeds (college) leave player_team empty
    # merge_pp looks stats up by PrizePicks' own (normalized) name, so hand it the pp_stats key for each code.
    pp_name = {}
    for k, code in cfg["pp_stats"].items():
        pp_name.setdefault(code, k)
    rows, seen = [], set()
    for ev in r.json():
        # College feeds use short school names ("Tennessee St."), but carry ESPN team ids: use ESPN's full names.
        teams = {espn_names.get(str(ev.get(f"{side}_team_id") or "").removeprefix(f"espn.{cfg['pl_sport'].split('_')[-1]}:"),
                                ev.get(f"{side}_team")) for side in ("home", "away")}
        for bk in ev.get("bookmakers", []):
            for m in bk.get("markets", []):
                code = cfg["pl_markets"].get(m.get("key"))
                if not code or m.get("suspended_at"):
                    continue
                for o in m.get("outcomes", []):
                    # "A + B" descriptions are PrizePicks two-player combo props, which the board doesn't model.
                    if o.get("dfs_odds_type") != "standard" or o.get("point") is None or " + " in (o.get("description") or ""):
                        continue
                    key = (o.get("description"), code)
                    if key in seen:
                        continue
                    seen.add(key)
                    # PropLine's player_team varies ("WAS Commanders", "Detroit", or empty): trust the roster first.
                    team = by_player.get(norm_name(o.get("description") or "")) or o.get("player_team")
                    mine = next((t for t in teams if _same_team(t, team)), None)
                    opp = next((t for t in teams if t != mine), None) if mine else None
                    rows.append({
                        "player": o.get("description"), "stat": pp_name.get(code, code), "line": o["point"],
                        "tier": "standard", "status": "active", "period": cfg.get("pp_period", "Full game"),
                        "team": abbr.get(team, team), "opponent": abbr.get(opp, opp),
                        "starts_at": ev["commence_time"], "fixture_id": f"pl{ev['id']}", "league": cfg.get("pp_league"),
                        "observed_at": o.get("last_seen_at"), "player_id": o.get("player_id"),
                    })
    write_json(sdir(sport) / "pp_raw.json", rows)
    # PrizePicks credits are untouched by a PropLine pull: carry the last known count so it stays visible.
    meta = {"fetched_at": now_iso(), "fetched_ts": time.time(), "source": "PropLine", "cost": 0,
            "credits_remaining": latest_credits("pp_meta.json") or meta_credits_before,
            "requests_remaining": int(r.headers.get("x-daily-remaining", -1)), "rows": len(rows)}
    write_json(meta_path, meta)
    return meta


async def fetch_pp(sport: str) -> dict:
    """Standard-tier PrizePicks lines (ParlayAPI's PrizePicks feed is mostly goblins/demons)."""
    cfg = sport_cfg(sport)
    meta_path = sdir(sport) / "pp_meta.json"
    meta = read_json(meta_path, {})
    if meta.get("fetched_ts") and time.time() - meta["fetched_ts"] < MIN_REFRESH_SECONDS:
        raise HTTPException(429, "PrizePicks lines were refreshed under 10 minutes ago.")
    if PL_KEY and cfg.get("pl_markets"):
        return await fetch_pp_propline(sport, cfg, meta_path)
    if not PP_KEY:
        raise HTTPException(500, "PRIZEPICKS_API_KEY missing from .env")
    # Billing is per block of 100 rows *requested*, so 100-row pages waste nothing on the last page.
    rows, remaining, pages, by_market = [], -1, 0, {}
    async with httpx.AsyncClient(timeout=60) as client:
        for market in cfg.get("pp_markets") or [None]:
            cursor, got = None, 0
            for _ in range(30):
                params = {"league": cfg["pp_league"], "tier": "standard", "view": "compact", "limit": 100}
                if market:
                    params["stat"] = market
                if cursor:
                    params["cursor"] = cursor
                r = await client.get("https://prizepicksapi.com/api/v1/projections", params=params, headers={
                    "Authorization": f"Bearer {PP_KEY}", "X-User-Request": "Private props research board refresh"})
                if r.status_code != 200:
                    raise HTTPException(r.status_code, f"PrizePicks API error: {r.text[:300]}")
                pages += 1
                body = r.json()
                got += len(body.get("data", []))
                rows += body.get("data", [])
                remaining = int(r.headers.get("x-credits-remaining", remaining))
                cursor = (body.get("meta") or {}).get("next_cursor")
                if not cursor:
                    break
            by_market[market or "all"] = got
    write_json(sdir(sport) / "pp_raw.json", rows)
    meta = {"fetched_at": now_iso(), "fetched_ts": time.time(), "credits_remaining": remaining,
            "rows": len(rows), "cost": pages, "by_market": by_market}
    write_json(meta_path, meta)
    return meta


# ---------------------------------------------------------------- line aggregation
def aggregate(sport: str, raw: list[dict]) -> dict:
    """Collapse ParlayAPI rows into one entry per (event, player, stat)."""
    markets = SPORTS[sport]["markets"]
    props: dict[tuple, dict] = {}
    for row in raw:
        stat = markets.get(row.get("market_key"))
        if not stat or row.get("period", "FULL") != "FULL" or not row.get("player"):
            continue
        player = clean_player(row["player"])
        key = (row["event_id"], norm_name(player), stat)
        p = props.setdefault(key, {
            "event_id": row["event_id"], "player": player, "stat": stat,
            "home": row.get("home_team"), "away": row.get("away_team"), "start": row["commence_time"],
            "dfs": {}, "books": [],
        })
        line = row["line"]
        for b in row.get("books", []):
            book = b["bookmaker"]
            tier = b.get("odds_type") or row.get("odds_type") or "standard"
            if b.get("is_dfs_flat_payout"):
                p["dfs"].setdefault(book, []).append({"line": line, "tier": tier})
            elif b.get("over_price") is not None and b.get("under_price") is not None:
                p["books"].append({"book": book, "title": b.get("bookmaker_title", book), "line": line,
                                   "over": b["over_price"], "under": b["under_price"]})
    return props


def merge_pp(sport: str, props: dict) -> None:
    """Attach PrizePicks API standard lines; add PP-only props the odds feed lacks."""
    cfg = SPORTS[sport]
    index = {(norm_name(p["player"]), p["stat"], p["start"][:10]): p for p in props.values()}
    for x in read_json(sdir(sport) / "pp_raw.json", []):
        stat = cfg["pp_stats"].get(norm_label(x.get("stat")))
        if not stat or x.get("period", "Full game") != cfg.get("pp_period", "Full game") or x.get("status", "active") != "active":
            continue
        key = (norm_name(x["player"]), stat, x["starts_at"][:10])
        p = index.get(key)
        if p is None:
            p = props[("pp", *key)] = index[key] = {
                "event_id": x.get("fixture_id", ""), "player": clean_player(x["player"]), "stat": stat,
                "home": None, "away": None, "start": x["starts_at"][:19] + "Z", "dfs": {}, "books": [],
                "pp_team": cfg["pp_team"].get(x.get("team"), x.get("team")),
                "pp_opp": cfg["pp_team"].get(re.sub(r"\s+[12][QH]$", "", x.get("opponent") or ""),
                                             re.sub(r"\s+[12][QH]$", "", x.get("opponent") or "")),
            }
        p["pp_api"] = x["line"]
        if x.get("tier", "standard") == "standard" and x.get("trending_count") is not None:
            p["pp_trend"] = {"n": x["trending_count"], "h1": x.get("trending_change_1h") or 0,
                             "moves": x.get("line_moves") or 0, "open": x.get("opening_line")}


# Exchanges (tiny margins, sharp money) count most, then the biggest market makers.
BOOK_WEIGHT = {"novig": 2.0, "prophetx": 2.0, "pinnacle": 3.0, "circa": 2.5, "fanduel": 1.5, "draftkings": 1.3,
               "bovada": .8, "fliff": .8}


def wfair(books: list[dict]) -> float | None:
    if not books:
        return None
    ws = [BOOK_WEIGHT.get(b["book"], 1.0) for b in books]
    return sum(w * devig(b["over"], b["under"]) for w, b in zip(ws, books)) / sum(ws)


def summarize(p: dict) -> dict:
    def main_line(book):
        std = [e["line"] for e in p["dfs"].get(book, []) if e["tier"] == "standard"]
        return std[0] if std else None

    pp = p.get("pp_api", main_line("prizepicks"))
    alts = sorted({(e["line"], e["tier"]) for e in p["dfs"].get("prizepicks", [])
                   if e["tier"] in ("goblin", "demon")})
    cons_line = fair_over = None
    books_at = []
    if p["books"]:
        counts: dict[float, int] = {}
        for b in p["books"]:
            counts[b["line"]] = counts.get(b["line"], 0) + 1
        cons_line = max(counts, key=lambda ln: (counts[ln], -abs(ln - pp) if pp is not None else 0))
        books_at = [b for b in p["books"] if b["line"] == cons_line]
        fair_over = wfair(books_at)
    same = [b for b in p["books"] if pp is not None and b["line"] == pp]
    fair_at_pp = wfair(same)
    return {
        "pp": pp, "pp_alts": [{"line": l, "tier": t} for l, t in alts], "pp_trend": p.get("pp_trend"),
        "ud": main_line("underdog"), "sleeper": main_line("sleeper"),
        "cons_line": cons_line, "n_books": len(books_at),
        "fair_over": None if fair_over is None else round(100 * fair_over, 1),
        "fair_at_pp": None if fair_at_pp is None else round(100 * fair_at_pp, 1),
        "fair_at_pp_books": len(same),
    }


async def get_payouts() -> list:
    path = DATA / "payouts.json"
    if not fresh(path, 7 * 86400):
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                r = await client.get("https://prizepicksapi.com/api/v1/demo/payouts")  # free, no key
                r.raise_for_status()
                write_json(path, r.json())
        except httpx.HTTPError:
            pass
    return (read_json(path, {}) or {}).get("data", [])

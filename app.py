"""Private player-prop research board (NBA, NFL, MLB).

Lines: ParlayAPI /props (3 credits per refresh) and prizepicksapi.com standard lines (~4 credits),
       only when you click Refresh.
Stats: ESPN public game logs, box scores, rosters and injuries (free, cached on disk).
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import statistics
import time
import unicodedata
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from sources import mlb_lineups, mlb_pitcher, soccer_lineups, nfl_depth, nfl_snaps, nfl_usage, nfl_weather, player_news
from sports import SPORTS, norm_label

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def load_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


load_env()
PARLAY_KEY = os.environ.get("PARLAY_API_KEY", "")
PP_KEY = os.environ.get("PRIZEPICKS_API_KEY", "")
ESPN_SITE = "https://site.api.espn.com/apis/site/v2/sports/{path}"
ESPN_LOG = "https://site.web.api.espn.com/apis/common/v3/sports/{path}/athletes/{id}/gamelog"
UA = {"User-Agent": "propboard/0.2"}

MIN_REFRESH_SECONDS = 10 * 60  # guard against burning credits by double-clicking
LOG_TTL = 3 * 3600
ROSTER_TTL = 24 * 3600
INJURY_TTL = 30 * 60
SEASON_TTL = 6 * 3600


def sport_cfg(sport: str) -> dict:
    if sport not in SPORTS:
        raise HTTPException(404, f"unknown sport {sport}")
    return SPORTS[sport]


def sdir(sport: str, *sub: str) -> Path:
    p = DATA.joinpath(sport, *sub)
    p.mkdir(parents=True, exist_ok=True)
    return p


# ---------------------------------------------------------------- helpers
NAME_ALIASES = {  # feed spelling -> ESPN spelling (both already normalized)
    "alexandre sarr": "alex sarr", "cam johnson": "cameron johnson", "ron holland": "ronald holland",
    "nic claxton": "nicolas claxton", "herb jones": "herbert jones", "kenyon martin": "kj martin",
    "cameron skattebo": "cam skattebo", "cameron ward": "cam ward", "chigoziem okonkwo": "chig okonkwo",
    "kevin concepcion": "kc concepcion", "matthew hibner": "matt hibner",
}


def clean_player(name: str) -> str:
    """Drop the '(BOS)' style team tag some feeds append."""
    return re.sub(r"\s*\([A-Z]{2,4}\)\s*$", "", name).strip()


def norm_name(name: str) -> str:
    s = unicodedata.normalize("NFKD", clean_player(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'’`-]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return NAME_ALIASES.get(s, s)


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(p: Path, obj) -> None:
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(p)


def fresh(p: Path, ttl: float) -> bool:
    return p.exists() and time.time() - p.stat().st_mtime < ttl


def american_to_prob(a: float) -> float:
    return 100 / (a + 100) if a > 0 else -a / (-a + 100)


def devig(over: float, under: float) -> float:
    """No-vig probability of the over from a paired American-odds market."""
    po, pu = american_to_prob(over), american_to_prob(under)
    return po / (po + pu)


def mean(xs, default=None):
    xs = list(xs)
    return statistics.mean(xs) if xs else default


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


async def fetch_pp(sport: str) -> dict:
    """Standard-tier PrizePicks lines (ParlayAPI's PrizePicks feed is mostly goblins/demons)."""
    cfg = sport_cfg(sport)
    if not PP_KEY:
        raise HTTPException(500, "PRIZEPICKS_API_KEY missing from .env")
    meta_path = sdir(sport) / "pp_meta.json"
    meta = read_json(meta_path, {})
    if meta.get("fetched_ts") and time.time() - meta["fetched_ts"] < MIN_REFRESH_SECONDS:
        raise HTTPException(429, "PrizePicks lines were refreshed under 10 minutes ago.")
    rows, cursor, remaining = [], None, -1
    async with httpx.AsyncClient(timeout=60) as client:
        for _ in range(12):
            params = {"league": cfg["pp_league"], "tier": "standard", "view": "compact", "limit": 300}  # billed per 100 requested
            if cursor:
                params["cursor"] = cursor
            r = await client.get("https://prizepicksapi.com/api/v1/projections", params=params, headers={
                "Authorization": f"Bearer {PP_KEY}", "X-User-Request": "Private props research board refresh"})
            if r.status_code != 200:
                raise HTTPException(r.status_code, f"PrizePicks API error: {r.text[:300]}")
            body = r.json()
            rows += body.get("data", [])
            remaining = int(r.headers.get("x-credits-remaining", remaining))
            cursor = (body.get("meta") or {}).get("next_cursor")
            if not cursor:
                break
    write_json(sdir(sport) / "pp_raw.json", rows)
    meta = {"fetched_at": now_iso(), "fetched_ts": time.time(), "credits_remaining": remaining,
            "rows": len(rows)}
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
    """NBA back-to-backs and 3-in-4s trim a starter's expected minutes a little; long rest is noted."""
    if sport != "nba" or not games:
        return
    d0 = date.fromisoformat(row["start"][:10])
    prev = [d for d in (date.fromisoformat(g["date"]) for g in games) if d < d0]
    if not prev:
        return
    gap = (d0 - prev[0]).days
    in3 = sum(1 for d in prev if (d0 - d).days <= 3)
    ctx["rest_days"] = gap - 1
    factor = 1.0
    if gap == 1:
        ctx["flags"].append({"t": "Back-to-back", "k": "warn"})
        factor = .97
    elif in3 >= 2:
        ctx["flags"].append({"t": "3 in 4 nights", "k": "warn"})
        factor = .98
    elif 5 <= gap < 10:
        ctx["flags"].append({"t": f"{gap - 1} days rest", "k": "info"})
    if factor < 1 and ctx.get("exp_min") and ctx.get("starter_now"):
        ctx["exp_min"] = round(ctx["exp_min"] * factor, 1)
        if ctx.get("_per_min") is not None:
            ctx["proj"] = round(ctx["_per_min"] * ctx["exp_min"], 1)
            if row["line"] is not None:
                ctx["p_model"] = p_over_normal(ctx["proj"], ctx["_sd"], row["line"])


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
    by_id = {v["id"]: v for v in roster.values()}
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


def generic_proj(sport: str, row: dict, ctx: dict, series: list, lg_total: float | None) -> None:
    """Projection for sports without a minutes model: recent/season average scaled by defense, game total,
    NFL game script and snap trend. Small counts use a Poisson model, bigger ones a normal model."""
    if sport == "nba" or ctx.get("proj") is not None or len(series) < 5 or row["line"] is None:
        return
    base = (.8 * mean(series[:5]) + .2 * mean(series)) if ctx.get("mismatch") else (
        .5 * mean(series[:5]) + .5 * mean(series))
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
        p = p_over_poisson(mu, row["line"])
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
    recent = sorted(graded + [r for r in picked if r.get("outcome") == "push"],
                    key=lambda r: r["start"], reverse=True)[:200]
    return {"sport": sport, "days": days, "tracked": len(recs), "picked": len(picked), "pending": pending,
            "overall": agg(graded), "top6": agg(top6), "buckets": buckets, "by_src": by_src, "by_stat": by_stat,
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
    tables = {"power": None, "flex": None}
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


# ---------------------------------------------------------------- Telegram alerts (your own bot)
ENV_PATH = ROOT / ".env"


def env_get(key: str) -> str:
    try:
        for line in ENV_PATH.read_text().splitlines():
            if line.startswith(key + "="):
                return line.split("=", 1)[1].strip()
    except OSError:
        pass
    return ""


def env_set(key: str, value: str) -> None:
    lines = [l for l in (ENV_PATH.read_text().splitlines() if ENV_PATH.exists() else []) if not l.startswith(key + "=")]
    lines.append(f"{key}={value}")
    ENV_PATH.write_text("\n".join(lines) + "\n")
    os.chmod(ENV_PATH, 0o600)


def telegram_send(text: str) -> bool:
    tok, chat = env_get("TELEGRAM_BOT_TOKEN"), env_get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return False
    try:
        r = httpx.post(f"https://api.telegram.org/bot{tok}/sendMessage", timeout=15,
                       data={"chat_id": chat, "text": text, "disable_web_page_preview": "true"})
        return r.status_code == 200
    except httpx.HTTPError:
        return False


# ---------------------------------------------------------------- injury-news alerts
MAIN_STAT = {"nba": "PTS", "cbb": "PTS", "nfl": "RR_YDS", "nhl": "PTS", "mlb": "H", "epl": "SOT", "cfb": "RR_YDS", "nba1q": "PTS"}


def board_players(sport: str) -> set[str]:
    """Normalized names with a line on the latest pulled board."""
    names = {norm_name(clean_player(r["player"])) for r in read_json(sdir(sport) / "props_raw.json", []) or []
             if r.get("player")}
    names |= {norm_name(clean_player(x["player"])) for x in read_json(sdir(sport) / "pp_raw.json", []) or []
              if x.get("player")}
    return names


def without_split(sport: str, out_id: str, mate_id: str, stat: str) -> dict | None:
    """Teammate's average in games the out player missed vs played (box scores + cached game log)."""
    boxes = BOXES.get(sport) or load_boxes(sport)
    games = [g for g in read_json(sdir(sport, "logs") / f"{mate_id}.json", []) or [] if not g.get("post")]
    wo, wi = [], []
    for g in games:
        box = boxes.get(g["eid"])
        if not box:
            continue
        played = {str(r["id"]) for rows in box.values() for r in rows if not r["dnp"]}
        (wi if str(out_id) in played else wo).append(g["v"].get(stat, 0))
    if len(wo) < 2 or len(wi) < 3:
        return None
    return {"n": len(wo), "without": round(mean(wo), 1), "with": round(mean(wi), 1),
            "delta": round(mean(wo) - mean(wi), 1)}


async def injury_watch(sport: str, state: dict) -> None:
    """Alert when a player with props (or a teammate of players with props) is newly ruled out."""
    cfg = SPORTS[sport]
    path = sdir(sport) / "injuries.json"
    if path.exists():
        path.touch(exist_ok=True)
        os.utime(path, (0, 0))  # force a fresh pull
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        inj = await get_injuries(client, sport)
        roster = await get_roster(client, sport)
    seen_path = sdir(sport) / "inj_seen.json"
    seen = read_json(seen_path, None)
    now_out = {n: v["status"] for n, v in inj.items() if is_out(cfg, v)}
    write_json(seen_path, now_out)
    if seen is None:
        return  # first run: remember who is out, don't alert on the whole list
    on_board = board_players(sport)
    if not on_board:
        return
    pending_legs = [(e, l) for e in (read_json(BANK_PATH, {"entries": []}) or {"entries": []})["entries"]
                    if e.get("status") == "pending" for l in e["legs"] if l.get("sport") == sport]
    stat = MAIN_STAT.get(sport, "PTS")
    st_inj = {"before": {}, "pulled": False}
    st_all = get_settings()
    newly = [nm for nm in now_out if nm not in seen and roster.get(nm)]
    if newly and st_all.get("refresh_on_injury"):
        left = latest_credits("pp_meta.json")
        if left is None or left - 12 >= st_all["reserve_pp"]:
            st_inj["before"] = pp_lines(sport)
            try:
                await fetch_pp(sport)
                st_inj["pulled"] = True
                sched_log(state, f"{cfg['label']}: pulled PrizePicks lines after injury news")
            except HTTPException as e:
                sched_log(state, f"{cfg['label']}: PrizePicks pull after injury news failed: {e.detail}")
    for nm, status in now_out.items():
        if nm in seen:
            continue
        info = roster.get(nm)
        if not info:
            continue
        mates = [v for k, v in roster.items() if v["team_abbr"] == info["team_abbr"] and k != nm and k in on_board]
        if nm not in on_board and not mates:
            continue
        lines = []
        splits = []
        for m in mates:
            sp = without_split(sport, info["id"], m["id"], stat)
            if sp and sp["delta"] > 0:
                splits.append((m["name"], sp))
        splits.sort(key=lambda x: -x[1]["delta"])
        for name, sp in splits[:4]:
            lines.append(f"{name}: {sp['without']} {stat} without him vs {sp['with']} with (+{sp['delta']}, {sp['n']} games)")
        mine = [l for e, l in pending_legs if norm_name(l.get("player", "")) == nm]
        detail = inj[nm].get("detail") or ""
        title = f"🚑 {cfg['label']}: {info['name']} ({info['team_abbr']}) {status.upper()}"
        body = (detail[:160] + "\n" if detail else "")
        if mine:
            body += f"⚠ He's in {len(mine)} of your pending entries (that leg should void).\n"
        if lines:
            body += "Teammates who usually gain:\n" + "\n".join("• " + x for x in lines) + "\n"
        elif mates:
            body += "Teammates with props: " + ", ".join(m["name"] for m in mates[:6]) + "\n"
        ben = [n for n, _ in splits[:4]] or [m["name"] for m in mates[:4]]
        body += stale_lines(sport, ben, st_inj)
        body += "PrizePicks lines can lag news; check before you play."
        notify(title, body)
        sched_log(state, f"{cfg['label']}: injury alert for {info['name']}")



# ---------------------------------------------------------------- health check
def credit_runway() -> list[dict]:
    """Projected credit use until the 1st of next month vs what's left (each provider resets monthly)."""
    st = get_settings()
    today = date.today()
    nxt = date(today.year + (today.month == 12), today.month % 12 + 1, 1)
    days = (nxt - today).days
    out = []
    for name, meta, cost, reserve in (("ParlayAPI", "props_meta.json", 5, st["reserve_parlay"]),
                                      ("PrizePicks", "pp_meta.json", 3, st["reserve_pp"])):
        left = latest_credits(meta)
        key = "odds" if name == "ParlayAPI" else "pp"
        per_week = sum(len(c["times"]) * len(c["days"]) for c in st["sports"].values() if c.get(key))
        need = round(per_week * cost * days / 7)
        out.append({"name": name, "left": left, "need": need, "reserve": reserve, "reset": nxt.isoformat(),
                    "short": left is not None and left - reserve < need})
    return out


async def health_report() -> list[str]:
    issues = []
    try:
        async with httpx.AsyncClient(timeout=15, headers=UA) as client:
            r = await client.get(ESPN_SITE.format(path="basketball/nba") + "/scoreboard")
            r.raise_for_status()
    except httpx.HTTPError as e:
        issues.append(f"ESPN isn't answering ({type(e).__name__}); stats and grading pause until it's back.")
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get("https://parlay-api.com/v1/sports/basketball_nba/props/coverage",
                                 headers={"X-API-Key": PARLAY_KEY})
            if r.status_code in (401, 403):
                issues.append("ParlayAPI rejected the key; sportsbook odds can't refresh.")
    except httpx.HTTPError:
        issues.append("ParlayAPI isn't answering; sportsbook odds can't refresh right now.")
    for c in credit_runway():
        if c["short"]:
            issues.append(f"{c['name']} credits: {c['left']} left, the schedule needs about {c['need']} before the "
                          f"{c['reset'][5:]} reset (keeping {c['reserve']} in reserve). Scheduled pulls will pause.")
    state = read_json(STATE_PATH, {}) or {}
    since = datetime.now(timezone.utc) - timedelta(hours=24)
    errs = [l for l in state.get("log", []) if "error" in l["msg"].lower() and parse_ts(l["at"]) >= since]
    if len(errs) >= 3:
        issues.append(f"{len(errs)} scheduler errors in the last day, latest: {errs[0]['msg'][:140]}")
    st = get_settings()
    if st.get("backup"):
        d = Path(st.get("backup_dir") or default_backup_dir()).expanduser()
        zips = sorted(d.glob("propboard-*.zip")) if d.exists() else []
        if not zips or time.time() - zips[-1].stat().st_mtime > 2.2 * 86400:
            issues.append(f"No backup in the last 2 days (folder: {d}).")
    return issues


async def health_check(state: dict) -> None:
    sent = state.setdefault("health_sent", {})
    today = date.today().isoformat()
    for msg in await health_report():
        key = msg[:40]
        if sent.get(key) == today:
            continue
        sent[key] = today
        notify("⚠️ PropBoard health", msg)
        sched_log(state, f"Health: {msg[:120]}")
    for k in [k for k, v in sent.items() if v < (date.today() - timedelta(days=7)).isoformat()]:
        sent.pop(k)


# ---------------------------------------------------------------- Telegram: digest, commands, live entry updates
def active_sports(days: float = 4) -> list[str]:
    """Sports whose lines (odds or PrizePicks) were pulled recently."""
    def ts(m):
        if m.get("fetched_ts"):
            return m["fetched_ts"]
        return parse_ts(m["fetched_at"]).timestamp() if m.get("fetched_at") else 0

    def last(s):
        return max(ts(read_json(sdir(s) / n, {}) or {}) for n in ("props_meta.json", "pp_meta.json"))
    return [s for s in SPORTS if time.time() - last(s) < days * 86400]


def top_picks(sport: str, n: int = 5) -> list[dict]:
    now = datetime.now(timezone.utc)
    rows = [r for r in LAST_ROWS.get(sport, []) if r["pick"] and r["pp"] is not None and not r["out"]
            and parse_ts(r["start"]) > now]
    rows.sort(key=lambda r: (-("books" in r["pick"]["src"]), -r["pick"]["p"]))
    out, seen = [], set()
    for r in rows:
        if r["player"] in seen:
            continue
        seen.add(r["player"])
        out.append(r)
        if len(out) >= n:
            break
    return out


def fmt_pick(r: dict) -> str:
    side = "More" if r["pick"]["side"] == "O" else "Less"
    return f'{r["player"]} ({r["team"]}) {side} {r["line"]} {r["stat"].replace("_", " ")} · {r["pick"]["p"]:.0f}%'


async def send_digest() -> str:
    parts = [f"☀️ PropBoard · {datetime.now().strftime('%a %b %d')}"]
    since = datetime.now(timezone.utc) - timedelta(hours=30)
    for sport in SPORTS:
        recs = []
        for f in sorted(sdir(sport, "picks").glob("*.json"))[-3:]:
            recs += [r for r in (read_json(f, {}) or {}).values() if r.get("graded_at") and r.get("pick")
                     and r.get("pp") and parse_ts(r["graded_at"]) >= since and r.get("outcome") in ("over", "under")]
        if recs:
            won = sum(1 for r in recs if (r["outcome"] == "over") == (r["pick"]["side"] == "O"))
            best = sorted(recs, key=lambda r: -r["pick"]["p"])[:6]
            bw = sum(1 for r in best if (r["outcome"] == "over") == (r["pick"]["side"] == "O"))
            parts.append(f"{SPORTS[sport]['label']} yesterday: {won}/{len(recs)} ({100 * won / len(recs):.0f}%) · top 6: {bw}/{len(best)}")
    bank = (await settle_bankroll())["summary"]
    if bank["entries"]:
        parts.append(f"Bankroll: {'+' if bank['profit'] >= 0 else '-'}${abs(bank['profit']):.2f} "
                     f"({bank['roi'] if bank['roi'] is not None else 0}% ROI) · ${bank['pending_stake']:.2f} pending")
    for sport in active_sports():
        try:
            await build_board(sport)
        except Exception:  # noqa: BLE001 - a failed board shouldn't stop the digest
            continue
        tp = top_picks(sport)
        if tp:
            parts.append(f"\n{SPORTS[sport]['label']} top picks:\n" + "\n".join("• " + fmt_pick(r) for r in tp))
    text = "\n".join(parts)
    await asyncio.to_thread(telegram_send, text)
    return text


async def live_updates(state: dict) -> None:
    """Message when a leg of a pending entry is clinched or busts, and when an entry settles."""
    book = read_json(BANK_PATH, {"entries": []}) or {"entries": []}
    sent = state.setdefault("live_sent", {})
    now = datetime.now(timezone.utc)
    legs, owners = [], []
    for e in book["entries"]:
        if e.get("status") != "pending":
            continue
        for i, l in enumerate(e["legs"]):
            if l.get("start") and parse_ts(l["start"]) <= now and not sent.get(f'{e["id"]}:{i}'):
                legs.append({"id": f'{e["id"]}:{i}', "sport": l["sport"], "espn_id": None, "team": l.get("team"),
                             "stat": l["stat"], "line": l["line"], "start": l["start"], "player": l["player"]})
                owners.append((e, l))
    if legs:
        roster_ids = {}
        for x in legs:
            ro = read_json(sdir(x["sport"]) / "roster.json", {}) or {}
            x["espn_id"] = (ro.get(norm_name(x["player"])) or {}).get("id")
            roster_ids[x["id"]] = x["espn_id"]
        res = await slip_live([x for x in legs if x["espn_id"]])
        for r in res:
            x = next(l for l in legs if l["id"] == r["id"])
            e, l = owners[legs.index(x)]
            if r.get("value") is None:
                continue
            over = r["value"] > l["line"]
            side_ok = over if l["side"] == "O" else r["value"] < l["line"]
            clinched = l["side"] == "O" and over
            if r["state"] == "post" or clinched:
                sent[r["id"]] = True
                mark = "✅" if side_ok else "❌"
                await asyncio.to_thread(telegram_send, f'{mark} {l["player"]} {"More" if l["side"] == "O" else "Less"} '
                                        f'{l["line"]} {l["stat"].replace("_", " ")}: {r["value"]:g}'
                                        f'{"" if r["state"] == "post" else " (already over)"}')
    done = state.setdefault("settled_sent", [])
    for e in (await settle_bankroll())["entries"]:
        if e["status"] == "settled" and e["id"] not in done:
            done.append(e["id"])
            prof = e["payout"] - e["stake"]
            await asyncio.to_thread(telegram_send, f'{"💰" if prof > 0 else "🧾"} {e["type"].title()} {len(e["legs"])}-pick '
                                    f'settled: {e["hits"]}/{len(e["legs"]) - e.get("voids", 0)} hit · paid ${e["payout"]:.2f} '
                                    f'on ${e["stake"]:.2f} ({"+" if prof >= 0 else "-"}${abs(prof):.2f})')
    del done[:-200]


async def tg_command(text: str) -> str:
    parts = text.strip().split(maxsplit=1)
    cmd, arg = parts[0].lower().split("@")[0], (parts[1].strip() if len(parts) > 1 else "")
    if cmd in ("/start", "/help"):
        return ("Commands:\n/top [nba|nfl|nhl|cbb] best picks now\n/player name props and picks\n"
                "/live your pending entries, live\n/bank bankroll summary\n/digest today's summary\n"
                "/best [2-6] [sport] best Power slip\n/status health and credits")
    if cmd == "/top":
        sports = [arg.lower()] if arg.lower() in SPORTS else active_sports()
        out = []
        for sp in sports:
            if sp not in LAST_ROWS:
                await build_board(sp)
            tp = top_picks(sp, 8)
            if tp:
                out.append(f"{SPORTS[sp]['label']}:\n" + "\n".join("• " + fmt_pick(r) for r in tp))
        return "\n\n".join(out) or "No upcoming picks on the board."
    if cmd == "/player":
        if not arg:
            return "Usage: /player tatum"
        q = norm_name(arg)
        hits = []
        for sp in active_sports():
            if sp not in LAST_ROWS:
                await build_board(sp)
            hits += [r for r in LAST_ROWS[sp] if q in norm_name(r["player"]) and r["line"] is not None]
        if not hits:
            return f"No props found for “{arg}”."
        hits.sort(key=lambda r: -(r["pick"]["p"] if r["pick"] else 0))
        return "\n".join(("• " + fmt_pick(r) if r["pick"] else f'• {r["player"]} {r["stat"]} {r["line"]} (no pick: {"OUT" if r["out"] else "no data"})')
                         + (f' · L10 {r["l10"]["hits"]}/{r["l10"]["n"]}' if r.get("l10") else "") for r in hits[:12])
    if cmd == "/bank":
        b = (await settle_bankroll())["summary"]
        return (f"Profit {'+' if b['profit'] >= 0 else '-'}${abs(b['profit']):.2f} · ROI {b['roi'] if b['roi'] is not None else '–'}% · "
                f"{b['won']}/{b['settled']} entries in profit · ${b['pending_stake']:.2f} pending")
    if cmd == "/live":
        B = await settle_bankroll()
        pend = [e for e in B["entries"] if e["status"] == "pending"]
        if not pend:
            return "No pending entries. Log one from the slip panel."
        lines = []
        for e in pend[:5]:
            legs = []
            for l in e["legs"]:
                ro = read_json(sdir(l["sport"]) / "roster.json", {}) or {}
                legs.append({**l, "id": l.get("pick_id"), "espn_id": (ro.get(norm_name(l["player"])) or {}).get("id")})
            live = {x["id"]: x for x in await slip_live([x for x in legs if x["espn_id"]])}
            lines.append(f'{e["type"].title()} ${e["stake"]:g}:')
            for l in legs:
                x = live.get(l["id"]) or {}
                v = x.get("value")
                lines.append(f'  {l["player"]} {"More" if l["side"] == "O" else "Less"} {l["line"]} {l["stat"]}: '
                             + (f'{v:g} ({x.get("detail", "")})' if v is not None else x.get("state", "pre")))
        return "\n".join(lines)
    if cmd == "/status":
        issues = await health_report()
        cr = " · ".join(f"{c['name']} {c['left']} credits" for c in credit_runway())
        return ("✅ All good. " if not issues else "⚠️ " + "\n⚠️ ".join(issues) + "\n") + cr
    if cmd == "/best":
        bits = arg.split()
        n = int(bits[0]) if bits and bits[0].isdigit() else 3
        sp = next((b for b in bits if b in SPORTS), None) or (active_sports() or ["nba"])[0]
        res = await best_slip(sp, n, "power")
        if not res["slips"]:
            return "No slip found."
        sl = res["slips"][0]
        return (f"Best {n}-pick Power ({SPORTS[sp]['label']}): all hit {sl['all']}%, exp. return {sl['ev']:+.0f}%\n"
                + "\n".join(f'• {l["player"]} {"More" if l["side"] == "O" else "Less"} {l["line"]} {l["stat"]} · {l["p"]:.0f}%'
                            for l in sl["legs"]))
    if cmd == "/digest":
        await send_digest()
        return ""
    return "Unknown command. Send /help."


async def telegram_poll(state_ref: dict) -> None:
    """Answer commands from your linked chat only."""
    offset = 0
    while True:
        tok, chat = env_get("TELEGRAM_BOT_TOKEN"), env_get("TELEGRAM_CHAT_ID")
        if not tok or not chat:
            await asyncio.sleep(60)
            continue
        try:
            async with httpx.AsyncClient(timeout=40) as client:
                r = await client.get(f"https://api.telegram.org/bot{tok}/getUpdates",
                                     params={"timeout": 30, "offset": offset})
            for u in r.json().get("result", []):
                offset = u["update_id"] + 1
                m = u.get("message") or {}
                if str((m.get("chat") or {}).get("id")) != chat or not (m.get("text") or "").startswith("/"):
                    continue
                try:
                    reply = await tg_command(m["text"])
                except Exception as e:  # noqa: BLE001
                    reply = f"Something went wrong: {type(e).__name__}"
                if reply:
                    await asyncio.to_thread(telegram_send, reply[:3900])
        except (httpx.HTTPError, ValueError):
            await asyncio.sleep(15)


# ---------------------------------------------------------------- line info for injury alerts, watchlist alerts
def pp_lines(sport: str) -> dict:
    """(normalized player, stat label) -> PrizePicks standard line from the last pull."""
    return {(norm_name(clean_player(x["player"])), x.get("stat")): x["line"]
            for x in read_json(sdir(sport) / "pp_raw.json", []) or []
            if x.get("player") and x.get("line") is not None and x.get("tier", "standard") == "standard"}


def stale_lines(sport: str, names: list[str], st_inj: dict) -> str:
    now_lines = pp_lines(sport)
    meta = read_json(sdir(sport) / "pp_meta.json", {}) or {}
    when = meta.get("fetched_at", "")
    try:
        when = parse_ts(when).astimezone().strftime("%a %-I:%M %p")
    except ValueError:
        pass
    out = []
    for name in names:
        nm = norm_name(name)
        mine = sorted(((k[1], v) for k, v in now_lines.items() if k[0] == nm), key=lambda x: x[0] or "")[:3]
        if not mine:
            continue
        bits = []
        for statlabel, ln in mine:
            before = st_inj["before"].get((nm, statlabel))
            if st_inj["pulled"] and before is not None:
                bits.append(f"{statlabel} {ln}" + (" (not moved yet)" if before == ln else f" (moved from {before})"))
            else:
                bits.append(f"{statlabel} {ln}")
        out.append(f"{name}: " + ", ".join(bits))
    if not out:
        return ""
    head = "PrizePicks lines now:" if st_inj["pulled"] else f"PrizePicks lines as of {when}:"
    return head + "\n" + "\n".join("• " + x for x in out) + "\n"


async def watch_alerts(sport: str, rows: list[dict], state: dict) -> None:
    """Telegram/Mac message when a starred player gets a new line or a line moves."""
    watch = {w.split(":", 1)[1] for w in (read_json(UI_PATH, {}) or {}).get("watch", []) if w.startswith(sport + ":")}
    if not watch:
        return
    prev = state.setdefault("watch_lines", {})
    msgs = []
    now = datetime.now(timezone.utc)
    for r in rows:
        if r["player"] not in watch or r["line"] is None or parse_ts(r["start"]) <= now:
            continue
        old = prev.get(r["id"])
        if old is None:
            msgs.append(f'New: {r["player"]} {r["stat"]} {r["line"]}' + (f' · pick {fmt_side(r)}' if r["pick"] else ""))
        elif abs(old - r["line"]) >= .5:
            msgs.append(f'Moved: {r["player"]} {r["stat"]} {old} → {r["line"]}' + (f' · pick {fmt_side(r)}' if r["pick"] else ""))
        prev[r["id"]] = r["line"]
    if len(prev) > 3000:
        for k in list(prev)[:len(prev) - 3000]:
            prev.pop(k)
    if msgs:
        notify(f"⭐ {SPORTS[sport]['label']} watchlist", "\n".join(msgs[:15]))


def fmt_side(r: dict) -> str:
    return f'{"More" if r["pick"]["side"] == "O" else "Less"} {r["pick"]["p"]:.0f}%'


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


# ---------------------------------------------------------------- weekly report, nightly backup
async def weekly_report() -> str:
    since = datetime.now(timezone.utc) - timedelta(days=7)
    parts = ["📊 PropBoard week in review"]
    for sport in SPORTS:
        recs = []
        for f in sorted(sdir(sport, "picks").glob("*.json"))[-10:]:
            recs += [r for r in (read_json(f, {}) or {}).values() if r.get("pick") and r.get("pp")
                     and r.get("outcome") in ("over", "under") and parse_ts(r["start"]) >= since]
        if not recs:
            continue
        won = lambda r: (r["outcome"] == "over") == (r["pick"]["side"] == "O")  # noqa: E731
        w = sum(1 for r in recs if won(r))
        parts.append(f"\n{SPORTS[sport]['label']}: {w}/{len(recs)} ({100 * w / len(recs):.0f}%)")
        hi = [r for r in recs if r["pick"]["p"] >= 60]
        if hi:
            parts.append(f"  Picks ≥60%: {sum(1 for r in hi if won(r))}/{len(hi)}")
        by = {}
        for r in recs:
            by.setdefault(r["stat"], []).append(won(r))
        ranked = sorted(((k, sum(v) / len(v), len(v)) for k, v in by.items() if len(v) >= 10), key=lambda x: -x[1])
        if ranked:
            parts.append("  Best: " + ", ".join(f"{k} {100 * pct:.0f}% ({n})" for k, pct, n in ranked[:3]))
            parts.append("  Worst: " + ", ".join(f"{k} {100 * pct:.0f}% ({n})" for k, pct, n in ranked[-2:]))
    B = await settle_bankroll()
    wk = [e for e in B["entries"] if e.get("settled_at") and parse_ts(e["settled_at"]) >= since]
    if wk:
        prof = sum((e.get("payout") or 0) - e["stake"] for e in wk)
        parts.append(f"\nBankroll this week: {'+' if prof >= 0 else '-'}${abs(prof):.2f} on {len(wk)} entries")
    text = "\n".join(parts) if len(parts) > 1 else "📊 No graded picks this week yet."
    await asyncio.to_thread(telegram_send, text)
    return text


ICLOUD = Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs"


def default_backup_dir() -> str:
    return str((ICLOUD if ICLOUD.exists() else Path.home() / "Documents") / "PropBoard Backups")


def run_backup(dest: str, keep: int = 30) -> str:
    """Zip pick history, bankroll and settings (never .env) into dest; keep the newest `keep`."""
    import zipfile
    d = Path(dest).expanduser()
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"propboard-{date.today().isoformat()}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in [DATA / "bankroll.json", DATA / "settings.json", UI_PATH]:
            if f.exists():
                z.write(f, f.relative_to(DATA))
        for sport in SPORTS:
            for f in list(sdir(sport, "picks").glob("*.json")) + [sdir(sport) / "weights.json"]:
                if f.exists():
                    z.write(f, f.relative_to(DATA))
    for old in sorted(d.glob("propboard-*.zip"))[:-keep]:
        old.unlink()
    return str(out)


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
                mu = .5 * mean(rec[:5]) + .5 * mean(rec)
                pm = (p_over_poisson(mu, line) if mean(rec) < 6 and min(rec) >= 0
                      else p_over_normal(mu, max(statistics.pstdev(rec), 1.0), line))
                p = (W["m"] * pm + W["h"] * hist) / (W["m"] + W["h"]) if W["m"] + W["h"] > 0 else hist
                p = min(max(.5 + (p - .5) * .75 * W["s"], .02), .98)
                if actual == line:
                    continue
                preds.append((max(p, 1 - p), (actual > line) == (p >= .5), stat))
    return preds


def _unused_replay_tail(preds):
    if not preds:
        return {"n": 0}
    buckets = []
    for lo, hi in ((50, 55), (55, 60), (60, 65), (65, 101)):
        b = [(p, y) for p, y, _ in preds if lo <= 100 * p < hi]
        if b:
            buckets.append({"label": f"{lo}–{hi if hi < 101 else 100}%", "n": len(b),
                            "pct": round(100 * sum(y for _, y in b) / len(b), 1),
                            "pred": round(100 * mean(p for p, _ in b), 1)})
    hits = sum(y for _, y, _ in preds)
    return {"n": len(preds), "pct": round(100 * hits / len(preds), 1), "pred": round(100 * mean(p for p, _, _ in preds), 1),
            "buckets": buckets, "built_at": now_iso()}


# ---------------------------------------------------------------- settings, scheduled refresh, alerts
SETTINGS_PATH, STATE_PATH = DATA / "settings.json", DATA / "sched_state.json"
DEFAULT_SETTINGS = {
    "sports": {
        "nba": {"odds": False, "pp": False, "times": ["11:00", "17:30"], "days": [0, 1, 2, 3, 4, 5, 6]},
        "nfl": {"odds": False, "pp": False, "times": ["11:00"], "days": [3, 6]},
        "mlb": {"odds": False, "pp": False, "times": ["11:00", "17:00"], "days": [0, 1, 2, 3, 4, 5, 6]},
        "nhl": {"odds": False, "pp": False, "times": ["11:00"], "days": [0, 1, 2, 3, 4, 5, 6]},
        "cbb": {"odds": False, "pp": False, "times": ["11:00"], "days": [0, 1, 2, 3, 4, 5, 6]},
        "epl": {"odds": False, "pp": False, "times": ["08:00"], "days": [5, 6]},
        "cfb": {"odds": False, "pp": False, "times": ["10:00"], "days": [5]},
        "nba1q": {"odds": False, "pp": False, "times": ["11:00"], "days": [0, 1, 2, 3, 4, 5, 6]},
    },
    "reserve_parlay": 200, "reserve_pp": 20, "alerts": True, "alert_min": 64,
    "injury_alerts": True, "digest": True, "digest_time": "10:00", "live_updates": True,
    "gap_min": 1.5, "refresh_on_injury": False, "weekly_report": True, "backup": True, "backup_dir": "",
    "bankroll": 0, "kelly_fraction": .25, "max_stake_pct": 5,
    # Underdog changes these and shows per-pick multipliers on many lines: check your app and edit.
    "ud_payouts": [
        {"entry_type": "standard", "picks": 2, "payouts": [{"hits": 2, "multiplier": 3}]},
        {"entry_type": "standard", "picks": 3, "payouts": [{"hits": 3, "multiplier": 6}]},
        {"entry_type": "standard", "picks": 4, "payouts": [{"hits": 4, "multiplier": 10}]},
        {"entry_type": "standard", "picks": 5, "payouts": [{"hits": 5, "multiplier": 20}]},
        {"entry_type": "standard", "picks": 6, "payouts": [{"hits": 6, "multiplier": 35}]},
        {"entry_type": "insured", "picks": 3, "payouts": [{"hits": 3, "multiplier": 3}, {"hits": 2, "multiplier": 1}]},
        {"entry_type": "insured", "picks": 4, "payouts": [{"hits": 4, "multiplier": 6}, {"hits": 3, "multiplier": 1.5}]},
        {"entry_type": "insured", "picks": 5, "payouts": [{"hits": 5, "multiplier": 10}, {"hits": 4, "multiplier": 2.5}]},
        {"entry_type": "insured", "picks": 6, "payouts": [{"hits": 6, "multiplier": 25}, {"hits": 5, "multiplier": 2.6}]},
    ],
}


def get_settings() -> dict:
    st = json.loads(json.dumps(DEFAULT_SETTINGS))
    saved = read_json(SETTINGS_PATH, {}) or {}
    for k, v in saved.items():
        if k == "sports":
            for sp, c in v.items():
                if sp in st["sports"]:
                    st["sports"][sp].update(c)
        elif k in st:
            st[k] = v
    return st


def clean_settings(body: dict) -> dict:
    st = get_settings()
    for sp, c in (body.get("sports") or {}).items():
        if sp not in st["sports"] or not isinstance(c, dict):
            continue
        t = st["sports"][sp]
        for k in ("odds", "pp"):
            if k in c:
                t[k] = bool(c[k])
        if "times" in c:
            t["times"] = sorted({x for x in c["times"] if isinstance(x, str) and re.fullmatch(r"[0-2]\d:[0-5]\d", x)
                                 and int(x[:2]) < 24})[:6]
        if "days" in c:
            t["days"] = sorted({int(d) for d in c["days"] if str(d).isdigit() and 0 <= int(d) <= 6})
    for k in ("reserve_parlay", "reserve_pp", "alert_min"):
        if k in body:
            st[k] = max(0, min(int(body[k]), 1000))
    for k in ("gap_min", "kelly_fraction", "max_stake_pct", "bankroll"):
        if k in body:
            try:
                st[k] = max(0.0, min(float(body[k]), 1e7))
            except (TypeError, ValueError):
                pass
    if isinstance(body.get("backup_dir"), str):
        st["backup_dir"] = body["backup_dir"].strip()[:400]
    for k in ("alerts", "injury_alerts", "digest", "live_updates", "refresh_on_injury", "weekly_report", "backup"):
        if k in body:
            st[k] = bool(body[k])
    if isinstance(body.get("ud_payouts"), list):
        try:
            ud = [{"entry_type": str(e["entry_type"])[:20], "picks": int(e["picks"]),
                   "payouts": [{"hits": int(x["hits"]), "multiplier": float(x["multiplier"])} for x in e["payouts"]]}
                  for e in body["ud_payouts"]][:30]
            st["ud_payouts"] = ud
        except (KeyError, TypeError, ValueError):
            pass
    if isinstance(body.get("digest_time"), str) and re.fullmatch(r"[0-2]\d:[0-5]\d", body["digest_time"]):
        st["digest_time"] = body["digest_time"]
    return st


def latest_credits(name: str) -> int | None:
    metas = [read_json(sdir(s) / name, {}) or {} for s in SPORTS]
    m = max(metas, key=lambda m: m.get("fetched_ts") or 0)
    return m.get("credits_remaining")


def sched_log(state: dict, msg: str) -> None:
    state.setdefault("log", []).insert(0, {"at": now_iso(), "msg": msg})
    del state["log"][40:]


def notify(title: str, body: str) -> None:
    """Local macOS notification (no network)."""
    import subprocess
    script = 'on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv) sound name "Glass"\nend run'
    try:
        subprocess.run(["osascript", "-e", script, title, body], timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        pass
    telegram_send(f"{title}\n{body}")


async def run_scheduled(sport: str, st: dict, state: dict) -> None:
    c, label = st["sports"][sport], SPORTS[sport]["label"]
    if c["odds"]:
        left = latest_credits("props_meta.json")
        if left is not None and left - 5 < st["reserve_parlay"]:
            sched_log(state, f"{label}: skipped odds, {left} ParlayAPI credits left (reserve {st['reserve_parlay']})")
        else:
            try:
                m = await fetch_props(sport)
                sched_log(state, f"{label}: odds refreshed, {m['credits_remaining']} ParlayAPI credits left")
            except HTTPException as e:
                sched_log(state, f"{label}: odds not refreshed: {e.detail}")
    if c["pp"]:
        left = latest_credits("pp_meta.json")
        if left is not None and left - 6 < st["reserve_pp"]:
            sched_log(state, f"{label}: skipped PrizePicks, {left} credits left (reserve {st['reserve_pp']})")
        else:
            try:
                m = await fetch_pp(sport)
                sched_log(state, f"{label}: PrizePicks lines refreshed, {m['credits_remaining']} credits left")
            except HTTPException as e:
                sched_log(state, f"{label}: PrizePicks not refreshed: {e.detail}")
    b = await build_board(sport)
    if not st["alerts"]:
        return
    now = datetime.now(timezone.utc)
    today = date.today().isoformat()
    seen = set(state.setdefault("alerted", {}).get(today, []))
    hot = [r for r in b["rows"] if r["pick"] and r["pick"]["p"] >= st["alert_min"] and "books" in r["pick"]["src"]
           and r["pp"] is not None and not r["out"] and parse_ts(r["start"]) > now and r["id"] not in seen]
    hot.sort(key=lambda r: -r["pick"]["p"])
    gaps = [r for r in b["rows"] if r.get("gap") is not None and abs(r["gap"]) >= st.get("gap_min", 1.5)
            and r["n_books"] >= 3 and not r["out"] and parse_ts(r["start"]) > now and f'gap|{r["id"]}' not in seen
            and r["pick"] and (r["pick"]["side"] == "O") == (r["gap"] > 0)]
    gaps.sort(key=lambda r: -abs(r["gap"]))
    if hot or gaps:
        state["alerted"] = {today: sorted(seen | {r["id"] for r in hot} | {f'gap|{r["id"]}' for r in gaps})}
        lines = [fmt_pick(r) for r in hot[:5]]
        if gaps:
            lines.append("Line gaps (PrizePicks vs books):")
            lines += [f'{r["player"]} {r["stat"]}: PP {r["pp"]} vs books {r["cons_line"]} '
                      f'({"More" if r["gap"] > 0 else "Less"}, {r["n_books"]} books)' for r in gaps[:5]]
        n = len(hot) + len(gaps)
        notify(f"PropBoard {label}: {n} new pick{'s' if n > 1 else ''} / line gaps", "\n".join(lines))
        sched_log(state, f"{label}: alerted {len(hot)} picks and {len(gaps)} line gaps")
    await watch_alerts(sport, b["rows"], state)


_sched_lock = None


def _try_sched_lock() -> bool:
    """Only one PropBoard process (preview or always-on) runs the scheduler, so credits aren't spent twice."""
    global _sched_lock
    if _sched_lock:
        return True
    import fcntl
    f = open(DATA / "scheduler.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return False
    _sched_lock = f
    return True


async def scheduler() -> None:
    await asyncio.sleep(15)
    while not _try_sched_lock():
        await asyncio.sleep(300)
    asyncio.create_task(telegram_poll({}))
    last_grade = 0.0
    while True:
        state = read_json(STATE_PATH, {}) or {}
        try:
            st, now = get_settings(), datetime.now()
            ran = state.setdefault("ran", {})
            for sport, c in st["sports"].items():
                if not (c["odds"] or c["pp"]) or now.weekday() not in c["days"]:
                    continue
                for t in c["times"]:
                    slot = now.replace(hour=int(t[:2]), minute=int(t[3:]), second=0, microsecond=0)
                    key = f"{sport}|{now.date()}|{t}"
                    if slot <= now < slot + timedelta(minutes=30) and key not in ran:
                        ran[key] = time.time()
                        write_json(STATE_PATH, state)
                        await run_scheduled(sport, st, state)
            cutoff = time.time() - 8 * 86400
            state["ran"] = {k: v for k, v in ran.items() if v > cutoff}
            dkey = f"digest|{now.date()}"
            dt = st.get("digest_time", "10:00")
            dslot = now.replace(hour=int(dt[:2]), minute=int(dt[3:]), second=0, microsecond=0)
            if st.get("digest") and dslot <= now < dslot + timedelta(minutes=30) and dkey not in ran:
                ran[dkey] = time.time()
                write_json(STATE_PATH, state)
                await send_digest()
                sched_log(state, "Sent the morning summary")
            if st.get("weekly_report") and now.weekday() == 6 and now.hour == 20 and f"weekly|{now.date()}" not in ran:
                ran[f"weekly|{now.date()}"] = time.time()
                await weekly_report()
                sched_log(state, "Sent the weekly report")
            if st.get("backup") and now.hour == 3 and now.minute >= 30 and f"backup|{now.date()}" not in ran:
                ran[f"backup|{now.date()}"] = time.time()
                try:
                    out = await asyncio.to_thread(run_backup, st.get("backup_dir") or default_backup_dir())
                    sched_log(state, f"Backed up to {out}")
                except OSError as e:
                    sched_log(state, f"Backup failed: {e}")
            if st.get("live_updates", True) and time.time() - state.get("live_ts", 0) > 300:
                state["live_ts"] = time.time()
                await live_updates(state)
            if time.time() - state.get("health_ts", 0) > 6 * 3600:
                state["health_ts"] = time.time()
                await health_check(state)
            if st.get("injury_alerts", True) and time.time() - state.get("inj_ts", 0) > 1800:
                state["inj_ts"] = time.time()
                for sport in SPORTS:
                    if sport in active_sports():
                        try:
                            await injury_watch(sport, state)
                        except (httpx.HTTPError, ValueError, KeyError) as e:
                            sched_log(state, f"{SPORTS[sport]['label']}: injury check failed ({type(e).__name__})")
            if time.time() - last_grade > 3600:
                last_grade = time.time()
                for sport in SPORTS:
                    n = await grade(sport)
                    if n:
                        sched_log(state, f"{SPORTS[sport]['label']}: graded {n} props")
                    wf = sdir(sport) / "weights.json"
                    if not fresh(sdir(sport) / "calib.json", 86400):
                        await asyncio.to_thread(calibrate, sport)
                    if not fresh(wf, 86400):
                        w = await asyncio.to_thread(tune, sport)
                        if w["status"] == "fitted":
                            sched_log(state, f"{SPORTS[sport]['label']}: retuned pick weights from {w['n']} graded picks")
        except Exception as e:  # keep the loop alive; show the problem in the settings panel
            sched_log(state, f"Scheduler error: {type(e).__name__}: {e}")
        write_json(STATE_PATH, state)
        await asyncio.sleep(60)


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


# ---------------------------------------------------------------- API
app = FastAPI(title="propboard")
LOCAL = {"127.0.0.1", "::1", "localhost"}


@app.middleware("http")
async def phone_access(request: Request, call_next):
    """Requests from this Mac pass; other devices (your phone) need the private access key once."""
    from fastapi.responses import HTMLResponse, RedirectResponse
    host = request.client.host if request.client else ""
    if host in LOCAL or request.url.path in ("/api/health","/static/manifest.json", "/static/icon-192.png",
                                             "/static/icon-512.png", "/static/apple-touch-icon.png"):
        return await call_next(request)
    key = env_get("PROPBOARD_ACCESS_KEY")
    import secrets as _s
    if request.url.path == "/login":
        given = request.query_params.get("key", "")
        if key and _s.compare_digest(given, key):
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie("pb_key", key, max_age=365 * 86400, httponly=True, samesite="strict")
            return resp
        return HTMLResponse("Wrong or missing key.", status_code=401)
    if key and _s.compare_digest(request.cookies.get("pb_key", ""), key):
        return await call_next(request)
    return HTMLResponse("<p style='font-family:sans-serif'>PropBoard is private. Open the phone link from "
                        "phone-link.txt on your Mac.</p>", status_code=401)


@app.get("/api/config")
async def config():
    return {k: {"label": c["label"], "stats": c["stats"], "log_cols": c["log_cols"],
                "dvp_positions": c["dvp_positions"], "has_minutes": c["has_minutes"]} for k, c in SPORTS.items()}


@app.get("/api/{sport}/board")
async def board(sport: str):
    return await build_board(sport)


async def _after_refresh(sport: str) -> None:
    try:
        b = await build_board(sport)
        state = read_json(STATE_PATH, {}) or {}
        await watch_alerts(sport, b["rows"], state)
        write_json(STATE_PATH, {**(read_json(STATE_PATH, {}) or {}), "watch_lines": state.get("watch_lines", {})})
    except Exception:  # noqa: BLE001 - alerts are best effort
        pass


@app.post("/api/{sport}/refresh")
async def refresh(sport: str):
    m = await fetch_props(sport)
    asyncio.create_task(_after_refresh(sport))
    return {"ok": True, **m}


@app.post("/api/{sport}/refresh_pp")
async def refresh_pp(sport: str):
    m = await fetch_pp(sport)
    asyncio.create_task(_after_refresh(sport))
    return {"ok": True, **m}


app.get("/api/{sport}/best_slip")(best_slip)

@app.get("/api/health")
async def health_api(full: bool = False):
    return {"ok": True, **({"issues": await health_report(), "credits": credit_runway()} if full else {})}


UI_PATH = DATA / "ui_state.json"


@app.get("/api/ui")
async def ui_get():
    return read_json(UI_PATH, {"watch": [], "slip": [], "updated": None}) or {"watch": [], "slip": []}


@app.post("/api/ui")
async def ui_set(request: Request):
    b = await request.json()
    cur = read_json(UI_PATH, {}) or {}
    if isinstance(b.get("watch"), list):
        cur["watch"] = [str(x)[:120] for x in b["watch"]][:500]
    if isinstance(b.get("slip"), list):
        cur["slip"] = b["slip"][:6]
    cur["updated"] = now_iso()
    write_json(UI_PATH, cur)
    return cur


@app.get("/api/{sport}/timing")
async def timing_api(sport: str, days: int = 90):
    sport_cfg(sport)
    return await asyncio.to_thread(timing, sport, max(7, min(days, 365)))


@app.get("/api/{sport}/replay")
async def replay_api(sport: str):
    sport_cfg(sport)
    path = sdir(sport) / "replay2.json"
    if not fresh(path, 86400):
        write_json(path, await asyncio.to_thread(replay, sport))
    return read_json(path, {})


@app.get("/api/{sport}/dvp")
async def dvp_table(sport: str):
    sport_cfg(sport)
    ensure_season(sport)
    return {"status": _season_status.get(sport, {}), **(read_json(sdir(sport) / "dvp.json", {}) or {})}


@app.get("/api/{sport}/player/{espn_id}")
async def player(sport: str, espn_id: str):
    sport_cfg(sport)
    if not espn_id.isdigit():
        raise HTTPException(400, "bad id")
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        games = await get_logs(client, asyncio.Semaphore(1), sport, espn_id)
    games = [g for g in games if SPORTS[sport]["played"](g["v"])]
    merge_box_stats(sport, espn_id, games)
    boxes = load_boxes(sport)
    for g in games:
        for rows in (boxes.get(g["eid"]) or {}).values():
            for r in rows:
                if r["id"] == espn_id:
                    g["starter"] = r["starter"]
    async with httpx.AsyncClient(timeout=20, headers=UA) as client:
        news = await player_news(client, SPORTS[sport]["espn"], sport, espn_id)
    return {"games": games, "news": news}


@app.on_event("startup")
async def _start_scheduler():
    asyncio.create_task(scheduler())


@app.get("/api/settings")
async def settings_get():
    state = read_json(STATE_PATH, {}) or {}
    return {"settings": get_settings(), "log": state.get("log", [])[:20],
            "credits": {"parlay": latest_credits("props_meta.json"), "pp": latest_credits("pp_meta.json")}}


@app.post("/api/settings")
async def settings_post(request: Request):
    st = clean_settings(await request.json())
    write_json(SETTINGS_PATH, st)
    return {"settings": st}


@app.post("/api/slip/corr")
async def slip_corr_api(request: Request):
    legs = (await request.json()).get("legs", [])[:6]
    return {"R": await slip_corr(legs)}


@app.post("/api/slip/live")
async def slip_live_api(request: Request):
    legs = (await request.json()).get("legs", [])[:12]
    return {"legs": await slip_live(legs)}


@app.get("/api/bankroll")
async def bankroll_get():
    return await settle_bankroll()


@app.post("/api/bankroll")
async def bankroll_add(request: Request):
    b = await request.json()
    legs = [{k: l.get(k) for k in ("pick_id", "sport", "player", "stat", "line", "side", "start", "team")}
            for l in (b.get("legs") or [])[:6]]
    if b.get("type") not in ("power", "flex") or len(legs) < 2:
        raise HTTPException(400, "Need a power or flex entry with 2-6 picks.")
    stake = float(b.get("stake") or 0)
    if not 0 < stake <= 100000:
        raise HTTPException(400, "Enter the amount you played.")
    import uuid
    book = read_json(BANK_PATH, {"entries": []}) or {"entries": []}
    book["entries"].append({"id": uuid.uuid4().hex[:12], "created": now_iso(), "type": b["type"], "stake": stake,
                            "legs": legs, "status": "pending", "note": str(b.get("note") or "")[:200]})
    write_json(BANK_PATH, book)
    return await settle_bankroll()


@app.post("/api/bankroll/{entry_id}")
async def bankroll_edit(entry_id: str, request: Request):
    b = await request.json()
    book = read_json(BANK_PATH, {"entries": []}) or {"entries": []}
    e = next((x for x in book["entries"] if x["id"] == entry_id), None)
    if not e:
        raise HTTPException(404, "No such entry.")
    if b.get("delete"):
        book["entries"].remove(e)
    elif "payout" in b:
        e.update(status="manual", payout=round(float(b["payout"]), 2), settled_at=now_iso())
    elif b.get("reopen"):
        e["status"] = "pending"
    write_json(BANK_PATH, book)
    return await settle_bankroll()


@app.get("/api/telegram")
async def telegram_status():
    return {"token": bool(env_get("TELEGRAM_BOT_TOKEN")), "chat": bool(env_get("TELEGRAM_CHAT_ID"))}


@app.post("/api/telegram")
async def telegram_setup(request: Request):
    """Save the bot token, then link the chat you last messaged the bot from, and send a test."""
    b = await request.json()
    tok = str(b.get("token") or "").strip()
    if tok:
        if not re.fullmatch(r"\d{5,}:[A-Za-z0-9_-]{20,}", tok):
            raise HTTPException(400, "That doesn't look like a bot token from @BotFather.")
        env_set("TELEGRAM_BOT_TOKEN", tok)
    tok = env_get("TELEGRAM_BOT_TOKEN")
    if not tok:
        raise HTTPException(400, "Paste your bot token first.")
    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(f"https://api.telegram.org/bot{tok}/getUpdates")
    if r.status_code != 200:
        raise HTTPException(400, "Telegram rejected the token.")
    chats = [u["message"]["chat"]["id"] for u in r.json().get("result", []) if u.get("message")]
    if not chats:
        raise HTTPException(400, "Token saved. Now send any message to your bot in Telegram, then click Link again.")
    env_set("TELEGRAM_CHAT_ID", str(chats[-1]))
    ok = await asyncio.to_thread(telegram_send, "PropBoard is linked. Pick alerts will arrive here.")
    return {"token": True, "chat": True, "test_sent": ok}


@app.get("/api/payouts")
async def payouts():
    return {"data": await get_payouts(), "ud": get_settings()["ud_payouts"]}


def _csv(rows: list[dict], cols: list[str], name: str):
    import csv as _csv_mod
    import io as _io
    from fastapi.responses import Response
    buf = _io.StringIO()
    w = _csv_mod.DictWriter(buf, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


@app.get("/api/export/picks.csv")
async def export_picks(sport: str = "nba", days: int = 90):
    sport_cfg(sport)
    cutoff = (date.today() - timedelta(days=max(1, min(days, 400)))).isoformat()
    rows = []
    for f in sorted(sdir(sport, "picks").glob("*.json")):
        if f.stem < cutoff:
            continue
        for r in (read_json(f, {}) or {}).values():
            pk = r.get("pick") or {}
            won = None
            if r.get("outcome") in ("over", "under") and pk:
                won = (r["outcome"] == "over") == (pk["side"] == "O")
            rows.append({**r, "side": pk.get("side"), "pick_pct": pk.get("p"), "source": pk.get("src"), "won": won})
    rows.sort(key=lambda r: r["start"])
    return _csv(rows, ["start", "player", "team", "opp", "stat", "open_line", "line", "pp", "side", "pick_pct", "source",
                       "open_fair", "fair", "actual", "outcome", "won"], f"propboard-{sport}-picks.csv")


@app.get("/api/export/board.csv")
async def export_board(sport: str = "nba"):
    rows = (await build_board(sport))["rows"]
    flat = [{"start": r["start"], "player": r["player"], "team": r["team"], "opp": r["opp"], "stat": r["stat"],
             "line": r["line"], "prizepicks": r["pp"], "underdog": r["ud"], "pick_side": (r["pick"] or {}).get("side"),
             "pick_pct": (r["pick"] or {}).get("p"), "source": (r["pick"] or {}).get("src"),
             "book_over_pct": r["fair_at_pp"] if r["fair_at_pp"] is not None else r["fair_over"],
             "l5": (r["l5"] or {}).get("pct"), "l10": (r["l10"] or {}).get("pct"), "season": (r["season"] or {}).get("pct"),
             "proj": r["ctx"].get("proj"), "injury": (r["injury"] or {}).get("status"),
             "flags": "; ".join(f["t"] for f in r["ctx"].get("flags", []))} for r in rows]
    return _csv(flat, list(flat[0]) if flat else ["player"], f"propboard-{sport}-board.csv")


@app.get("/api/export/bankroll.csv")
async def export_bankroll():
    B = await settle_bankroll()
    rows = [{"created": e["created"], "type": e["type"], "stake": e["stake"], "status": e["status"],
             "payout": e.get("payout"), "profit": None if e.get("payout") is None else round(e["payout"] - e["stake"], 2),
             "picks": " | ".join(f'{l["player"]} {"More" if l["side"] == "O" else "Less"} {l["line"]} {l["stat"]} '
                                 f'[{l.get("result") or "pending"}]' for l in e["legs"])} for e in B["entries"]]
    return _csv(rows, ["created", "type", "stake", "status", "payout", "profit", "picks"], "propboard-bankroll.csv")


@app.get("/api/{sport}/results")
async def results_api(sport: str, days: int = 30, pp_only: bool = False):
    sport_cfg(sport)
    graded = await grade(sport)
    return {"graded_now": graded, **results(sport, max(1, min(days, 365)), pp_only)}


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")

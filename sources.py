"""Extra free, keyless data sources.

- nflverse snap counts (GitHub release CSV, updated weekly): offensive snap share trends.
- Open-Meteo forecast: wind / rain / snow at outdoor NFL stadiums at kickoff.
- MLB StatsAPI schedule: probable pitchers and posted batting orders.
"""

from __future__ import annotations

import csv
import io
import json
import time
from datetime import datetime
from pathlib import Path

import httpx

DATA = Path(__file__).parent / "data"


def _cached(path: Path, ttl: float):
    if path.exists() and time.time() - path.stat().st_mtime < ttl:
        try:
            return json.loads(path.read_text())
        except ValueError:
            return None
    return None


def _save(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(path)


def _stale(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# ---------------------------------------------------------------- NFL snap counts (nflverse)
NFLVERSE_TEAM = {"LA": "LAR", "WAS": "WSH"}
SNAPS_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{year}.csv"


async def nfl_snaps(client: httpx.AsyncClient, year: int, norm_name) -> dict:
    """'name|ESPN team abbr' -> {season, l3, last, last_week, weeks}: offensive snap share in %."""
    path = DATA / "nfl" / "snaps.json"
    out = _cached(path, 12 * 3600)
    if out is not None:
        return out
    try:
        r = await client.get(SNAPS_URL.format(year=year), follow_redirects=True, timeout=60)
        r.raise_for_status()
    except httpx.HTTPError:
        return _stale(path) or {}
    by: dict[str, list] = {}
    for row in csv.DictReader(io.StringIO(r.text)):
        if row.get("game_type") != "REG":
            continue
        try:
            snaps, pct, wk = int(float(row["offense_snaps"] or 0)), float(row["offense_pct"] or 0), int(row["week"])
        except ValueError:
            continue
        if snaps <= 0:
            continue
        team = NFLVERSE_TEAM.get(row["team"], row["team"])
        by.setdefault(f'{norm_name(row["player"])}|{team}', []).append((wk, round(100 * pct)))
    out = {}
    for k, wks in by.items():
        wks.sort(reverse=True)
        pcts = [p for _, p in wks]
        out[k] = {"season": round(sum(pcts) / len(pcts)), "l3": round(sum(pcts[:3]) / len(pcts[:3])),
                  "last": pcts[0], "last_week": wks[0][0], "weeks": len(pcts)}
    _save(path, out)
    return out


# ---------------------------------------------------------------- NFL weather (Open-Meteo, outdoor stadiums)
NFL_STADIUMS = {  # ESPN abbr -> (lat, lon, roofed)
    "ARI": (33.528, -112.263, True), "ATL": (33.755, -84.401, True), "BAL": (39.278, -76.623, False),
    "BUF": (42.774, -78.787, False), "CAR": (35.226, -80.853, False), "CHI": (41.862, -87.617, False),
    "CIN": (39.095, -84.516, False), "CLE": (41.506, -81.700, False), "DAL": (32.748, -97.093, True),
    "DEN": (39.744, -105.020, False), "DET": (42.340, -83.046, True), "GB": (44.501, -88.062, False),
    "HOU": (29.685, -95.411, True), "IND": (39.760, -86.164, True), "JAX": (30.324, -81.637, False),
    "KC": (39.049, -94.484, False), "LV": (36.091, -115.184, True), "LAC": (33.953, -118.339, True),
    "LAR": (33.953, -118.339, True), "MIA": (25.958, -80.239, False), "MIN": (44.974, -93.258, True),
    "NE": (42.091, -71.264, False), "NO": (29.951, -90.081, True), "NYG": (40.814, -74.074, False),
    "NYJ": (40.814, -74.074, False), "PHI": (39.901, -75.168, False), "PIT": (40.447, -80.016, False),
    "SF": (37.403, -121.970, False), "SEA": (47.595, -122.332, False), "TB": (27.976, -82.503, False),
    "TEN": (36.166, -86.771, False), "WSH": (38.908, -76.864, False),
}


async def nfl_weather(client: httpx.AsyncClient, home: str, start_iso: str) -> dict | None:
    """Kickoff-hour forecast at the home stadium; None for roofed stadiums or unknown venues."""
    st = NFL_STADIUMS.get(home)
    if not st or st[2]:
        return None
    path = DATA / "nfl" / "weather" / f"{home}.json"
    fc = _cached(path, 3 * 3600)
    if fc is None:
        try:
            r = await client.get("https://api.open-meteo.com/v1/forecast", timeout=20, params={
                "latitude": st[0], "longitude": st[1], "timezone": "GMT", "forecast_days": 16,
                "wind_speed_unit": "mph", "temperature_unit": "fahrenheit", "precipitation_unit": "inch",
                "hourly": "temperature_2m,wind_speed_10m,wind_gusts_10m,precipitation,snowfall"})
            r.raise_for_status()
            fc = r.json()
            _save(path, fc)
        except httpx.HTTPError:
            fc = _stale(path)
    if not fc:
        return None
    hours = fc.get("hourly", {})
    key = datetime.fromisoformat(start_iso.replace("Z", "+00:00")).strftime("%Y-%m-%dT%H:00")
    try:
        i = hours["time"].index(key)
    except (KeyError, ValueError):
        return None
    w = {k: hours[k][i] for k in ("temperature_2m", "wind_speed_10m", "wind_gusts_10m", "precipitation", "snowfall")}
    return {"temp": round(w["temperature_2m"] or 0), "wind": round(w["wind_speed_10m"] or 0),
            "gust": round(w["wind_gusts_10m"] or 0), "rain": w["precipitation"] or 0, "snow": w["snowfall"] or 0}


# ---------------------------------------------------------------- MLB probable pitchers and lineups (StatsAPI)
async def mlb_lineups(client: httpx.AsyncClient, day: str, norm_name) -> dict:
    """name -> {order (1-9), probable (bool), opp_pitcher}; '__posted__' lists teams whose lineup is out."""
    path = DATA / "mlb" / "lineups" / f"{day}.json"
    out = _cached(path, 20 * 60)
    if out is not None:
        return out
    try:
        r = await client.get("https://statsapi.mlb.com/api/v1/schedule", timeout=20,
                             params={"sportId": 1, "date": day, "hydrate": "probablePitcher,lineups"})
        r.raise_for_status()
        js = r.json()
    except httpx.HTTPError:
        return _stale(path) or {}
    out: dict = {"__posted__": [], "__opp_sp__": {}}
    for d in js.get("dates", []):
        for g in d.get("games", []):
            teams, lu = g.get("teams", {}), g.get("lineups", {})
            for side, other in (("home", "away"), ("away", "home")):
                pp = teams.get(side, {}).get("probablePitcher")
                opp_pp = teams.get(other, {}).get("probablePitcher")
                players = lu.get(f"{side}Players") or []
                if pp:
                    out.setdefault(norm_name(pp["fullName"]), {})["probable"] = True
                if opp_pp:
                    out["__opp_sp__"][teams.get(side, {}).get("team", {}).get("name")] = {
                        "id": opp_pp["id"], "name": opp_pp["fullName"]}
                for i, p in enumerate(players):
                    out.setdefault(norm_name(p["fullName"]), {}).update(
                        order=i + 1, opp_pitcher=opp_pp and opp_pp["fullName"])
                if players:
                    out["__posted__"].append(teams.get(side, {}).get("team", {}).get("name"))
    _save(path, out)
    return out


async def mlb_pitcher(client: httpx.AsyncClient, pid: int, season: int) -> dict | None:
    """Season pitching line for one pitcher (ERA, WHIP, K%, batters faced), cached for a day."""
    path = DATA / "mlb" / "pitchers" / f"{pid}-{season}.json"
    out = _cached(path, 24 * 3600)
    if out is not None:
        return out or None
    try:
        r = await client.get(f"https://statsapi.mlb.com/api/v1/people/{pid}/stats", timeout=20,
                             params={"stats": "season", "group": "pitching", "season": season})
        r.raise_for_status()
        sp = (r.json().get("stats") or [{}])[0].get("splits") or []
    except (httpx.HTTPError, ValueError, IndexError):
        return _stale(path)
    st = sp[0]["stat"] if sp else {}
    bf = int(st.get("battersFaced") or 0)
    out = {"bf": bf, "era": float(st.get("era") or 0) if st.get("era") not in (None, "-.--") else None,
           "whip": float(st.get("whip") or 0) if st.get("whip") not in (None, "-.--") else None,
           "k_pct": round(int(st.get("strikeOuts") or 0) / bf, 3) if bf else None} if st else {}
    _save(path, out)
    return out or None


async def soccer_lineups(client: httpx.AsyncClient, espn_path: str, days: list[str], norm_name) -> dict:
    """norm name -> {starter (bool)}; '__posted__' lists teams whose starting XI is out (about an hour before kickoff)."""
    out: dict = {"__posted__": []}
    base = f"https://site.api.espn.com/apis/site/v2/sports/{espn_path}"
    for day in days:
        path = DATA / "soccer_lineups" / espn_path.replace("/", "_") / f"{day}.json"
        got = _cached(path, 15 * 60)
        if got is None:
            got = {"__posted__": []}
            try:
                sb = (await client.get(f"{base}/scoreboard", params={"dates": day.replace("-", "")}, timeout=20)).json()
                for ev in sb.get("events", []):
                    js = (await client.get(f"{base}/summary", params={"event": ev["id"]}, timeout=20)).json()
                    for t in js.get("rosters", []):
                        r = t.get("roster") or []
                        if sum(1 for x in r if x.get("starter")) < 11:
                            continue
                        got["__posted__"].append(t["team"]["displayName"])
                        for x in r:
                            got[norm_name(x["athlete"]["displayName"])] = {"starter": bool(x.get("starter"))}
            except (httpx.HTTPError, ValueError, KeyError):
                got = _stale(path) or {"__posted__": []}
            else:
                _save(path, got)
        out["__posted__"] += got.get("__posted__", [])
        out.update({k: v for k, v in got.items() if k != "__posted__"})
    return out


# ---------------------------------------------------------------- background refresh for slow downloads
import asyncio  # noqa: E402

_bg: dict[str, asyncio.Task] = {}


def _kick(name: str, coro_fn) -> None:
    """Run a slow refresh in the background once; callers use whatever is cached meanwhile."""
    t = _bg.get(name)
    if t is None or t.done():
        _bg[name] = asyncio.create_task(coro_fn())


# ---------------------------------------------------------------- NFL target share and red-zone usage (nflverse)
NV = "https://github.com/nflverse/nflverse-data/releases/download"


async def _build_usage(year: int, norm_name) -> None:
    import gzip
    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        st = await client.get(f"{NV}/stats_player/stats_player_week_{year}.csv")
        pbp = await client.get(f"{NV}/pbp/play_by_play_{year}.csv.gz")
    st.raise_for_status()
    pbp.raise_for_status()
    who, weeks = {}, {}
    for r in csv.DictReader(io.StringIO(st.text)):
        if r.get("season_type") != "REG":
            continue
        team = NFLVERSE_TEAM.get(r["team"], r["team"])
        key = f'{norm_name(r["player_display_name"])}|{team}'
        who[r["player_id"]] = key
        try:
            ts = float(r["target_share"]) if r["target_share"] not in ("", "NA") else None
        except ValueError:
            ts = None
        weeks.setdefault(key, {})[int(r["week"])] = {"ts": ts, "rzt": 0, "rzc": 0}
    for r in csv.DictReader(io.StringIO(gzip.decompress(pbp.content).decode())):
        if r.get("season_type") != "REG" or r.get("play_type") not in ("pass", "run") or r.get("two_point_attempt") == "1":
            continue
        try:
            yl, wk = float(r["yardline_100"]), int(r["week"])
        except ValueError:
            continue
        if yl > 20:
            continue
        for pid, k in ((r.get("receiver_player_id"), "rzt"), (r.get("rusher_player_id"), "rzc")):
            key = who.get(pid or "")
            if key and wk in weeks.get(key, {}):
                weeks[key][wk][k] += 1
    out = {}
    for key, wk in weeks.items():
        ws = sorted(wk, reverse=True)
        tsv = [wk[w]["ts"] for w in ws if wk[w]["ts"] is not None]
        l3 = ws[:3]
        out[key] = {
            "ts_season": round(100 * sum(tsv) / len(tsv), 1) if tsv else None,
            "ts_l3": round(100 * sum(tsv[:3]) / len(tsv[:3]), 1) if tsv else None,
            "rz_tgt": sum(wk[w]["rzt"] for w in ws), "rz_car": sum(wk[w]["rzc"] for w in ws),
            "rz_tgt_l3": sum(wk[w]["rzt"] for w in l3), "rz_car_l3": sum(wk[w]["rzc"] for w in l3),
            "games": len(ws)}
    _save(DATA / "nfl" / "usage.json", out)


def nfl_usage(year: int, norm_name) -> dict:
    path = DATA / "nfl" / "usage.json"
    if _cached(path, 12 * 3600) is None:
        _kick("usage", lambda: _build_usage(year, norm_name))
    return _stale(path) or {}


# ---------------------------------------------------------------- NFL depth charts (nflverse, ESPN ids)
OFF_POS = {"QB", "RB", "WR", "TE"}


async def _build_depth(year: int) -> None:
    latest: dict[str, str] = {}
    snaps: dict[tuple, dict] = {}  # (team, dt) -> {espn_id: (pos, rank)}
    async with httpx.AsyncClient(timeout=300, follow_redirects=True) as client:
        async with client.stream("GET", f"{NV}/depth_charts/depth_charts_{year}.csv") as resp:
            resp.raise_for_status()
            header = None
            buf = ""
            async for chunk in resp.aiter_text():
                buf += chunk
                lines = buf.split("\n")
                buf = lines.pop()
                for line in lines:
                    vals = next(csv.reader([line]))
                    if header is None:
                        header = vals
                        ix = {k: header.index(k) for k in ("dt", "team", "espn_id", "pos_abb", "pos_rank")}
                        continue
                    if len(vals) < len(header) or vals[ix["pos_abb"]] not in OFF_POS or not vals[ix["espn_id"]]:
                        continue
                    team, dt = NFLVERSE_TEAM.get(vals[ix["team"]], vals[ix["team"]]), vals[ix["dt"]][:10]
                    try:
                        rank = int(float(vals[ix["pos_rank"]]))
                    except ValueError:
                        continue
                    snaps.setdefault((team, dt), {})[vals[ix["espn_id"]]] = (vals[ix["pos_abb"]], rank)
                    if dt > latest.get(team, ""):
                        latest[team] = dt
    out = {}
    for team, dt in latest.items():
        older = sorted(d for t, d in snaps if t == team and d <= _days_before(dt, 6))
        prev = snaps.get((team, older[-1]), {}) if older else {}
        for eid, (pos, rank) in snaps[(team, dt)].items():
            out[eid] = {"pos": pos, "rank": rank, "prev": prev.get(eid, (None, None))[1], "as_of": dt}
    _save(DATA / "nfl" / "depth.json", out)


def _days_before(d: str, n: int) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(d) - timedelta(days=n)).isoformat()


def nfl_depth(year: int) -> dict:
    path = DATA / "nfl" / "depth.json"
    if _cached(path, 24 * 3600) is None:
        _kick("depth", lambda: _build_depth(year))
    return _stale(path) or {}


# ---------------------------------------------------------------- player news (ESPN, free)
async def player_news(client: httpx.AsyncClient, espn_path: str, sport: str, athlete_id: str) -> list[dict]:
    path = DATA / sport / "news.json"
    arts = _cached(path, 20 * 60)
    if arts is None:
        try:
            r = await client.get(f"https://site.api.espn.com/apis/site/v2/sports/{espn_path}/news",
                                 params={"limit": 100}, timeout=20)
            r.raise_for_status()
            arts = r.json().get("articles", [])
            _save(path, arts)
        except httpx.HTTPError:
            arts = _stale(path) or []
    out = []
    for a in arts:
        if any(str(c.get("athleteId")) == str(athlete_id) for c in a.get("categories", [])):
            out.append({"headline": a.get("headline"), "description": a.get("description"),
                        "published": a.get("published"),
                        "link": (a.get("links", {}).get("web", {}) or {}).get("href")})
    return out[:6]

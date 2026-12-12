"""Per-sport configuration: prop markets, stat formulas, positions and ESPN box-score parsing."""

from __future__ import annotations

import re


def num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def innings_to_outs(ip: float) -> float:
    whole = int(ip)
    return whole * 3 + round((ip - whole) * 10)


def norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


# ---------------------------------------------------------------- NBA
def nba_calc(r: dict) -> dict:
    pts, reb, ast = r.get("points", 0), r.get("totalRebounds", 0), r.get("assists", 0)
    fg3 = r.get("threePointFieldGoalsMade", 0)
    return {"MIN": r.get("minutes", 0), "PTS": pts, "REB": reb, "AST": ast, "3PM": fg3,
            "PRA": pts + reb + ast, "PR": pts + reb, "PA": pts + ast, "RA": reb + ast}


def nba_pos(pos: str) -> str | None:
    p = (pos or "").upper()
    return {"PG": "G", "SG": "G", "G": "G", "SF": "F", "PF": "F", "F": "F", "C": "C"}.get(p) or (
        {"G": "G", "F": "F", "C": "C"}.get(p[:1]) if p else None)


def nba_box(js: dict, id_pos: dict) -> dict:
    teams = {}
    for t in js["boxscore"]["players"]:
        st = t["statistics"][0]
        labels = st.get("labels") or []
        idx = {n: i for i, n in enumerate(labels)}
        rows = []
        for a in st["athletes"]:
            ath = a["athlete"]
            s = a.get("stats") or []
            dnp = bool(a.get("didNotPlay")) or not s
            raw = {}
            if not dnp:
                get = lambda k: num(str(s[idx[k]]).split("-")[0]) or 0.0  # noqa: E731
                raw = {"minutes": get("MIN"), "points": get("PTS"), "totalRebounds": get("REB"),
                       "assists": get("AST"), "threePointFieldGoalsMade": get("3PT")}
            rows.append({"id": ath["id"], "pos": nba_pos((ath.get("position") or {}).get("abbreviation")),
                         "starter": bool(a.get("starter")), "dnp": dnp, "v": nba_calc(raw) if raw else {}})
        teams[t["team"]["abbreviation"]] = rows
    return teams


NBA = {
    "key": "nba", "label": "NBA", "parlay": "basketball_nba", "espn": "basketball/nba", "pp_league": "NBA",
    # Only these PrizePicks markets are used; asking for just them roughly halves the credit cost of a pull.
    "pp_markets": ["Points", "Rebounds", "Assists", "3-PT Made", "Pts+Rebs+Asts", "Pts+Rebs", "Pts+Asts", "Rebs+Asts"],
    "season_start": "2026-10-15", "schedule": "daily", "has_minutes": True,
    "markets": {
        "player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST",
        "player_threes": "3PM", "player_three_pointers": "3PM", "player_threes_made": "3PM",
        "player_pts_rebs_asts": "PRA", "player_pra": "PRA", "player_pts_rebs": "PR",
        "player_pts_asts": "PA", "player_rebs_asts": "RA",
    },
    "stats": [("PTS", "Points"), ("REB", "Rebounds"), ("AST", "Assists"), ("3PM", "3-Pointers"),
              ("PRA", "Pts+Reb+Ast"), ("PR", "Pts+Reb"), ("PA", "Pts+Ast"), ("RA", "Reb+Ast")],
    "log_cols": ["MIN", "PTS", "REB", "AST", "3PM"],
    "calc": nba_calc, "pos": nba_pos, "dvp_positions": ["G", "F", "C"], "box": nba_box,
    "pp_stats": {"points": "PTS", "rebounds": "REB", "assists": "AST", "3ptmade": "3PM",
                 "ptsrebsasts": "PRA", "ptsrebs": "PR", "ptsasts": "PA", "rebsasts": "RA"},
    "pp_team": {"NYK": "NY", "GSW": "GS", "SAS": "SA", "NOP": "NO", "UTA": "UTAH", "WAS": "WSH"},
    # a teammate counts as "key" if he averages this many minutes
    "key_teammate": lambda v: v.get("MIN", 0) >= 20,
    "played": lambda v: v.get("MIN", 0) > 0,
    "out_statuses": {"out", "suspension"},
    "offseason_note": None,
}


# ---------------------------------------------------------------- NFL
def nfl_calc(r: dict) -> dict:
    g = lambda k: r.get(k, 0) or 0  # noqa: E731
    return {
        "PASS_YDS": g("passingYards"), "PASS_TD": g("passingTouchdowns"), "CMP": g("completions"),
        "PASS_ATT": g("passingAttempts"), "INT": g("interceptions"),
        "RUSH_YDS": g("rushingYards"), "RUSH_ATT": g("rushingAttempts"),
        "REC": g("receptions"), "REC_YDS": g("receivingYards"), "TGT": g("receivingTargets"),
        "RR_YDS": g("rushingYards") + g("receivingYards"), "PR_YDS": g("passingYards") + g("rushingYards"),
        "TOUCH": g("passingAttempts") + g("rushingAttempts") + g("receivingTargets"),
    }


def nfl_pos(pos: str) -> str | None:
    return {"QB": "QB", "RB": "RB", "FB": "RB", "WR": "WR", "TE": "TE"}.get((pos or "").upper())


def nfl_box(js: dict, id_pos: dict) -> dict:
    teams = {}
    for t in js["boxscore"]["players"]:
        per: dict[str, dict] = {}
        for cat in t.get("statistics", []):
            if cat.get("name") not in ("passing", "rushing", "receiving"):
                continue
            keys = cat.get("keys") or []
            for a in cat.get("athletes", []):
                raw = per.setdefault(a["athlete"]["id"], {})
                for k, v in zip(keys, a.get("stats") or []):
                    for kk, vv in zip(re.split(r"[/-]", k), re.split(r"[/-]", str(v))):
                        n = num(vv)
                        if n is not None and kk not in raw:
                            raw[kk] = n
        teams[t["team"]["abbreviation"]] = [
            {"id": aid, "pos": nfl_pos(id_pos.get(aid, "")), "starter": False, "dnp": False, "v": nfl_calc(raw)}
            for aid, raw in per.items()]
    return teams


NFL = {
    "key": "nfl", "label": "NFL", "parlay": "americanfootball_nfl", "espn": "football/nfl", "pp_league": "NFL",
    "season_start": "2026-09-01", "schedule": "weekly", "season_year": 2026, "weeks": 18, "has_minutes": False,
    "markets": {
        "player_pass_yds": "PASS_YDS", "player_passing_yards": "PASS_YDS",
        "player_pass_tds": "PASS_TD", "player_passing_tds": "PASS_TD",
        "player_pass_completions": "CMP", "player_passing_completions": "CMP",
        "player_pass_attempts": "PASS_ATT", "player_passing_attempts": "PASS_ATT",
        "player_interceptions_thrown": "INT", "player_passing_interceptions": "INT",
        "player_rush_yds": "RUSH_YDS", "player_rush_yards": "RUSH_YDS", "player_rushing_yards": "RUSH_YDS",
        "player_rush_attempts": "RUSH_ATT", "player_rushing_attempts": "RUSH_ATT",
        "player_receptions": "REC",
        "player_receiving_yards": "REC_YDS", "player_rec_yds": "REC_YDS", "player_receiving_yds": "REC_YDS",
        "player_reception_yds": "REC_YDS",
        "player_rush_rec_yds": "RR_YDS", "player_rush__rec_yards": "RR_YDS", "player_rush___rec_yards": "RR_YDS",
        "player_rush_plus_rec_yds": "RR_YDS", "player_rushing_and_receiving_yards": "RR_YDS",
        "player_rushing_receiving_yards": "RR_YDS", "player_rushing_+_receiving_yards": "RR_YDS",
        "player_rush_reception_yds": "RR_YDS",
        "player_pass_plus_rush_yds": "PR_YDS", "player_pass___rush_yards": "PR_YDS",
        "player_passing_rushing_yards": "PR_YDS", "player_passing_and_rushing_yards": "PR_YDS",
        "player_passing_+_rushing_yards": "PR_YDS",
        "player_rec_targets": "TGT", "player_receiving_targets": "TGT",
    },
    "stats": [("PASS_YDS", "Pass Yds"), ("PASS_TD", "Pass TD"), ("CMP", "Completions"), ("PASS_ATT", "Pass Att"),
              ("INT", "INT"), ("RUSH_YDS", "Rush Yds"), ("RUSH_ATT", "Rush Att"), ("REC", "Receptions"),
              ("REC_YDS", "Rec Yds"), ("TGT", "Targets"), ("RR_YDS", "Rush+Rec Yds"), ("PR_YDS", "Pass+Rush Yds")],
    "log_cols": ["CMP", "PASS_ATT", "PASS_YDS", "PASS_TD", "RUSH_ATT", "RUSH_YDS", "REC", "TGT", "REC_YDS"],
    "calc": nfl_calc, "pos": nfl_pos, "dvp_positions": ["QB", "RB", "WR", "TE"], "box": nfl_box,
    "pp_stats": {"passyards": "PASS_YDS", "passingyards": "PASS_YDS", "passtds": "PASS_TD",
                 "passcompletions": "CMP", "passattempts": "PASS_ATT", "intthrown": "INT",
                 "interceptionsthrown": "INT", "rushyards": "RUSH_YDS", "rushingyards": "RUSH_YDS",
                 "rushattempts": "RUSH_ATT", "receptions": "REC", "receivingyards": "REC_YDS",
                 "recyards": "REC_YDS", "rushrecyds": "RR_YDS", "rushrecyards": "RR_YDS",
                 "passrushyds": "PR_YDS", "passrushyards": "PR_YDS", "rectargets": "TGT"},
    "pp_team": {"WAS": "WSH", "LA": "LAR", "JAC": "JAX"},
    "key_teammate": lambda v: v.get("TOUCH", 0) >= 6,
    "played": lambda v: v.get("TOUCH", 0) > 0,
    "out_statuses": {"out", "injured reserve", "doubtful", "suspension"},
    "offseason_note": None,
}


# ---------------------------------------------------------------- MLB
def mlb_calc(r: dict) -> dict:
    g = lambda k: r.get(k, 0) or 0  # noqa: E731
    if "innings" in r:  # pitcher line
        return {"K": g("strikeouts"), "OUTS": innings_to_outs(g("innings")), "ER": g("earnedRuns"),
                "HA": g("hits"), "BB": g("walks"), "IP": g("innings")}
    return {"H": g("hits"), "TB": g("hits") + g("doubles") + 2 * g("triples") + 3 * g("homeRuns"),
            "R": g("runs"), "RBI": g("RBIs"), "HR": g("homeRuns"), "HRR": g("hits") + g("runs") + g("RBIs"),
            "SB": g("stolenBases"), "BB": g("walks"), "K": g("strikeouts"), "AB": g("atBats")}


def mlb_pos(pos: str) -> str | None:
    p = (pos or "").upper()
    return "P" if p in ("SP", "RP", "P") else ("H" if p else None)


MLB = {
    "key": "mlb", "label": "MLB", "parlay": "baseball_mlb", "espn": "baseball/mlb", "pp_league": "MLB",
    "season_start": "2027-03-20", "schedule": "none", "has_minutes": False,
    "markets": {
        "player_hits": "H", "batter_hits": "H", "player_total_bases": "TB", "batter_total_bases": "TB",
        "player_runs": "R", "batter_runs_scored": "R", "player_rbis": "RBI", "batter_rbis": "RBI",
        "player_home_runs": "HR", "batter_home_runs": "HR",
        "player_hits_runs_rbis": "HRR", "batter_hits_runs_rbis": "HRR",
        "player_stolen_bases": "SB", "batter_stolen_bases": "SB",
        "player_walks": "BB", "batter_walks": "BB", "pitcher_walks": "BB",
        "player_strikeouts": "K", "pitcher_strikeouts": "K", "player_pitcher_strikeouts": "K",
        "batter_strikeouts": "K",
        "player_pitching_outs": "OUTS", "pitcher_outs": "OUTS", "player_outs": "OUTS",
        "player_earned_runs": "ER", "pitcher_earned_runs": "ER",
        "player_hits_allowed": "HA", "pitcher_hits_allowed": "HA",
    },
    "stats": [("H", "Hits"), ("TB", "Total Bases"), ("R", "Runs"), ("RBI", "RBIs"), ("HR", "Home Runs"),
              ("HRR", "H+R+RBI"), ("SB", "Stolen Bases"), ("BB", "Walks"), ("K", "Strikeouts"),
              ("OUTS", "Pitching Outs"), ("ER", "Earned Runs"), ("HA", "Hits Allowed")],
    "log_cols": ["AB", "H", "TB", "R", "RBI", "HR", "BB", "K", "IP", "OUTS", "ER", "HA"],
    "calc": mlb_calc, "pos": mlb_pos, "dvp_positions": [], "box": None,
    "pp_stats": {"hits": "H", "totalbases": "TB", "runs": "R", "rbis": "RBI", "homeruns": "HR",
                 "hitsrunsrbis": "HRR", "stolenbases": "SB", "walks": "BB", "walksallowed": "BB",
                 "pitcherstrikeouts": "K", "hitterstrikeouts": "K", "strikeouts": "K",
                 "pitchingouts": "OUTS", "earnedrunsallowed": "ER", "hitsallowed": "HA"},
    "pp_team": {},
    "key_teammate": lambda v: False,
    "played": lambda v: v.get("AB", 0) + v.get("BB", 0) > 0 or v.get("IP", 0) > 0,
    "out_statuses": {"out", "60-day-il", "15-day-il", "10-day-il", "7-day-il", "suspension"},
    "offseason_note": "MLB is in the offseason, so no books are posting player props. Lines show up here once "
                      "spring training and Opening Day markets open (late March). Game logs use last season.",
}


# ---------------------------------------------------------------- NHL
def nhl_calc(r: dict) -> dict:
    g, a = r.get("goals", 0), r.get("assists", 0)
    return {"G": g, "A": a, "PTS": r.get("points", g + a), "SOG": r.get("shotsTotal", 0),
            "PPP": r.get("powerPlayGoals", 0) + r.get("powerPlayAssists", 0), "PM": r.get("plusMinus", 0),
            "SAVES": r.get("saves", 0), "GA": r.get("goalsAgainst", 0)}


def nhl_pos(pos: str) -> str | None:
    p = (pos or "").upper()
    return {"C": "F", "LW": "F", "RW": "F", "F": "F", "W": "F", "D": "D", "G": "G"}.get(p)


def _toi(v) -> float | None:
    m = re.fullmatch(r"(\d+):(\d+)", str(v))
    return round(int(m.group(1)) + int(m.group(2)) / 60, 2) if m else num(v)


def nhl_box(js: dict, id_pos: dict) -> dict:
    """Skater hits, blocks, faceoffs won, ice time (not in ESPN game logs) plus goalie saves."""
    teams = {}
    for t in js["boxscore"]["players"]:
        rows = []
        for cat in t.get("statistics", []):
            keys = cat.get("keys") or []
            for a in cat.get("athletes", []):
                st = a.get("stats") or []
                raw = {k: (_toi(v) if "timeOnIce" in k else num(v)) for k, v in zip(keys, st)}
                aid = a["athlete"]["id"]
                v = {"HIT": raw.get("hits") or 0, "BLK": raw.get("blockedShots") or 0,
                     "FOW": raw.get("faceoffsWon") or 0, "TOI": raw.get("timeOnIce") or 0,
                     "PM": raw.get("plusMinus") or 0, "SOG": raw.get("shotsTotal") or 0,
                     "G": raw.get("goals") or 0, "A": raw.get("assists") or 0}
                v["PTS"] = v["G"] + v["A"]
                if "saves" in raw:
                    v["SAVES"] = raw.get("saves") or 0
                rows.append({"id": aid, "pos": nhl_pos(id_pos.get(aid, "") or a["athlete"].get("position", {}).get("abbreviation", "")),
                             "starter": False, "dnp": not st, "v": v})
        teams[t["team"]["abbreviation"]] = rows
    return teams


NHL = {
    "key": "nhl", "label": "NHL", "parlay": "icehockey_nhl", "espn": "hockey/nhl", "pp_league": "NHL",
    "season_start": "2026-10-06", "schedule": "daily", "has_minutes": False,
    "box_stats": ["HIT", "BLK", "FOW", "TOI"],
    "markets": {
        "player_points": "PTS", "player_assists": "A", "player_goals": "G",
        "player_shots_on_goal": "SOG", "player_power_play_points": "PPP",
        "player_total_saves": "SAVES", "player_saves": "SAVES", "goalie_saves": "SAVES",
        "player_goals_against": "GA", "player_hits": "HIT", "player_blocks": "BLK",
        "player_blocked_shots": "BLK", "player_plus_minus": "PM", "player_time_on_ice": "TOI",
        "player_faceoffs_won": "FOW",
    },
    "stats": [("SOG", "Shots on Goal"), ("PTS", "Points"), ("A", "Assists"), ("G", "Goals"),
              ("HIT", "Hits"), ("BLK", "Blocked Shots"), ("FOW", "Faceoffs Won"), ("TOI", "Time on Ice"),
              ("PPP", "Power Play Pts"), ("PM", "Plus/Minus"), ("SAVES", "Goalie Saves"), ("GA", "Goals Against")],
    "log_cols": ["TOI", "G", "A", "SOG", "HIT", "BLK", "FOW", "SAVES"],
    "calc": nhl_calc, "pos": nhl_pos, "dvp_positions": ["F", "D"], "box": nhl_box,
    "pp_stats": {"shotsongoal": "SOG", "sog": "SOG", "points": "PTS", "assists": "A", "goals": "G",
                 "powerplaypoints": "PPP", "goaliesaves": "SAVES", "saves": "SAVES", "goalsagainst": "GA",
                 "goalsallowed": "GA", "hits": "HIT", "blockedshots": "BLK", "faceoffswon": "FOW",
                 "timeonice": "TOI", "plusminus": "PM"},
    "pp_team": {"NJD": "NJ", "SJS": "SJ", "TBL": "TB", "LAK": "LA", "UTA": "UTAH"},
    "key_teammate": lambda v: False,
    "played": lambda v: True,
    "out_statuses": {"out", "injured reserve", "long term injured reserve", "suspension"},
    "offseason_note": None,
}


# ---------------------------------------------------------------- College basketball (men's)
CBB = {
    **NBA,
    "key": "cbb", "label": "CBB", "parlay": "basketball_ncaab", "espn": "basketball/mens-college-basketball",
    "pp_league": "CBB", "season_start": "2026-11-02", "schedule": "none", "dvp_positions": [], "box": None,
    "pp_team": {}, "key_teammate": lambda v: False, "teams_params": {"limit": 500},
    "offseason_note": "Sportsbooks post very few college player props, so most CBB picks lean on game logs "
                      "and the minutes projection rather than book odds.",
}

# ---------------------------------------------------------------- English Premier League (soccer)
def epl_calc(r: dict) -> dict:
    g, a = r.get("totalGoals", 0), r.get("goalAssists", 0)
    return {"G": g, "A": a, "GA": g + a, "SHOT": r.get("totalShots", 0), "SOT": r.get("shotsOnTarget", 0),
            "FC": r.get("foulsCommitted", 0), "FS": r.get("foulsSuffered", 0), "YC": r.get("yellowCards", 0)}


def epl_pos(pos: str) -> str | None:
    p = (pos or "").upper()[:1]
    return {"G": "G", "D": "D", "M": "M", "F": "F"}.get(p)


EPL = {
    "key": "epl", "label": "EPL", "parlay": "soccer_epl", "espn": "soccer/eng.1", "pp_league": "EPL",
    "season_start": "2026-08-15", "schedule": "none", "has_minutes": False, "box": None, "box_stats": None,
    "markets": {"player_shots": "SHOT", "player_shots_on_target": "SOT", "player_shots_on_goal": "SOT",
                "player_assists": "A", "player_goals": "G", "player_goals_assists": "GA", "player_fouls": "FC"},
    "stats": [("SOT", "Shots on Target"), ("SHOT", "Shots"), ("GA", "Goal + Assist"), ("G", "Goals"),
              ("A", "Assists"), ("FC", "Fouls"), ("FS", "Fouls Drawn")],
    "log_cols": ["G", "A", "SHOT", "SOT", "FC", "FS"],
    "calc": epl_calc, "pos": epl_pos, "dvp_positions": [], "soccer": True,
    "pp_stats": {"shots": "SHOT", "shotsontarget": "SOT", "goals": "G", "assists": "A", "goalassist": "GA",
                 "goalsassists": "GA", "fouls": "FC", "foulsdrawn": "FS", "foulscommitted": "FC"},
    "pp_team": {}, "key_teammate": lambda v: False, "played": lambda v: True,
    "out_statuses": {"out", "injured", "suspension", "suspended"},
    "offseason_note": "Soccer game logs have no minutes, so a game off the bench counts like a full one. Starting "
                      "lineups come out about an hour before kickoff: refresh then, and bench players get flagged.",
}

# ---------------------------------------------------------------- College football (FBS)
CFB = {
    **NFL,
    "key": "cfb", "label": "CFB", "parlay": "americanfootball_ncaaf", "espn": "football/college-football",
    "pp_league": "CFB", "season_start": "2026-08-29", "schedule": "none", "dvp_positions": [], "box": None,
    "box_stats": None, "pp_team": {}, "teams_params": {"limit": 1000},
    "mismatch_band": (.75, 1.33),  # bowl opt-outs and backups: a line far from normal usually means news
    "offseason_note": "College football has no snap counts, target shares or depth charts in the free data, so "
                      "picks lean on game logs and book odds. Bowl players can opt out late: check news before playing.",
}

# ---------------------------------------------------------------- NBA first quarter (stats from play-by-play)
NBA1Q = {
    **NBA,
    "key": "nba1q", "label": "NBA 1Q", "pp_league": "NBA1Q", "schedule": "none", "has_minutes": False,
    "pp_markets": None,  # small board: one unfiltered pull is cheaper than one request per market
    "markets": {}, "no_odds": True, "q1": True, "pp_period": "1Q", "games_from": "nba", "dvp_positions": [], "box": None,
    "box_stats": None, "key_teammate": lambda v: False, "played": lambda v: True,
    "stats": [("PTS", "Points"), ("REB", "Rebounds"), ("AST", "Assists"), ("3PM", "3-PT Made"), ("PRA", "Pts+Rebs+Asts")],
    "log_cols": ["PTS", "REB", "AST", "3PM"],
    "offseason_note": "First-quarter stats come from ESPN play-by-play. Sportsbooks in our feed don't post quarter "
                      "props, so these picks rest on first-quarter game logs and a projection, with no book odds.",
}

# PropLine (prop-line.com) serves the same PrizePicks standard lines for free (1,000 requests a day, one request per
# sport), so it is the PrizePicks source wherever it covers a sport; the paid PrizePicks API is the fallback.
# pl_markets: PropLine market key -> our stat code.
_PL_HOOPS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST", "player_threes": "3PM",
             "player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR", "player_points_assists": "PA",
             "player_rebounds_assists": "RA"}
_PL_FOOTBALL = {"player_pass_yds": "PASS_YDS", "player_pass_tds": "PASS_TD", "player_pass_completions": "CMP",
                "player_pass_attempts": "PASS_ATT", "player_pass_interceptions": "INT", "player_rush_yds": "RUSH_YDS",
                "player_rush_attempts": "RUSH_ATT", "player_receptions": "REC", "player_reception_yds": "REC_YDS",
                "player_rush_reception_yds": "RR_YDS", "player_pass_rush_yds": "PR_YDS", "player_reception_targets": "TGT"}
NBA.update(pl_sport="basketball_nba", pl_markets=_PL_HOOPS)
CBB.update(pl_sport="basketball_ncaab", pl_markets=_PL_HOOPS)
NBA1Q.update(pl_sport="basketball_nba", pl_markets=_PL_HOOPS, pl_period="q1")
NFL.update(pl_sport="football_nfl", pl_markets=_PL_FOOTBALL)
CFB.update(pl_sport="football_ncaaf", pl_markets=_PL_FOOTBALL)
# NHL counts are noisy: a slower recency fade (30-game half-life) replay-tested better than 12 (2026-12-11).
NHL["ewma_hl"] = 30
NHL.update(pl_sport="hockey_nhl", pl_markets={
    "player_shots_on_goal": "SOG", "player_points": "PTS", "player_assists": "A", "player_goals": "G",
    "player_power_play_points": "PPP", "player_hits": "HIT", "player_blocked_shots": "BLK"})
EPL.update(pl_sport="soccer_epl", pl_markets={
    "player_shots": "SHOT", "player_shots_on_target": "SOT", "player_assists": "A", "player_fouls": "FC",
    "player_fouls_drawn": "FS"})

# Lines-only sports (lines.py): PrizePicks lines from the paid API, no free player stats, so no model.
LINES_SPORTS = {
    "golf": {"label": "Golf", "leagues": ["PGA", "EUROGOLF"],
             "stats": ["Strokes", "Birdies Or Better", "Bogeys or Worse", "Pars", "Greens In Regulation"]},
    "cricket": {"label": "Cricket", "leagues": ["CRICKET"], "stats": ["1st Inning Runs", "Fours", "Sixes"]},
    "tt": {"label": "Table Tennis", "leagues": ["TT"], "stats": ["Total Points", "Total Points Won"]},
}
SPORTS = {"nba": NBA, "nfl": NFL, "nhl": NHL, "cbb": CBB, "mlb": MLB, "epl": EPL, "cfb": CFB, "nba1q": NBA1Q}

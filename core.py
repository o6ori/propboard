"""Shared basics: paths, keys, small helpers, settings."""

from __future__ import annotations

import json
import math
import os
import re
import statistics
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

from sports import LINES_SPORTS, SPORTS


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
PL_KEY = os.environ.get("PROPLINE_API_KEY", "")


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
    """No-vig probability of the over from a paired American-odds market.

    Shin's method: books shade longshots more than favorites, so on a lopsided pair it gives the favorite a little
    more than plain normalising does (identical on an even pair)."""
    po, pu = american_to_prob(over), american_to_prob(under)
    s = po + pu
    if s <= 1:
        return po / s
    def shin(z):
        return [(math.sqrt(z * z + 4 * (1 - z) * x * x / s) - z) / (2 * (1 - z)) for x in (po, pu)]
    lo, hi = 0.0, .4
    for _ in range(60):  # solve for the insider share z that makes the two probabilities sum to 1
        z = (lo + hi) / 2
        if sum(shin(z)) > 1:
            lo = z
        else:
            hi = z
    a, b = shin((lo + hi) / 2)
    return a / (a + b)


def mean(xs, default=None):
    xs = list(xs)
    return statistics.mean(xs) if xs else default


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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
        for tk in ("times", "pp_times"):  # pp_times: PrizePicks lines on their own (free) schedule; [] = same as times
            if isinstance(c.get(tk), list):
                t[tk] = sorted({x for x in c[tk] if isinstance(x, str) and re.fullmatch(r"[0-2]\d:[0-5]\d", x)
                                and int(x[:2]) < 24})[:8]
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
    # PropLine pulls (free) carry no PrizePicks credit count, so only look at pulls that do.
    metas = [m for m in (read_json(sdir(s) / name, {}) or {} for s in [*SPORTS, *LINES_SPORTS]) if m.get("credits_remaining") is not None]
    if not metas:
        return None
    m = max(metas, key=lambda m: m.get("fetched_ts") or 0)
    return m.get("credits_remaining")


def sched_log(state: dict, msg: str) -> None:
    state.setdefault("log", []).insert(0, {"at": now_iso(), "msg": msg})
    del state["log"][40:]


UI_PATH = DATA / "ui_state.json"

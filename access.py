"""Who is asking: the owner (you) or a friend with a view-only key.

Friends get their own keys (data/access.json, private) so each can be cut off alone. A friend can read boards,
picks, results and use the slip builder; nothing that spends API credits or touches your bankroll, settings,
Telegram or synced slip.
"""

from __future__ import annotations

import os
import re
import secrets
import time

from alerts import env_get
from core import DATA, now_iso, read_json, write_json

ACCESS_PATH = DATA / "access.json"
LOCAL = {"127.0.0.1", "::1", "localhost"}
# A tunnel (Tailscale Funnel, Cloudflare) hands outside visitors to us from this Mac, so they look local.
PROXY_HEADERS = ("x-forwarded-for", "forwarded", "tailscale-funnel-request", "cf-connecting-ip", "x-real-ip")

FRIEND_GET = [re.compile(p) for p in (
    r"^/$", r"^/static/", r"^/api/config$", r"^/api/health$", r"^/api/whoami$", r"^/api/payouts$",
    r"^/api/settings$",  # answered with a stripped-down copy for friends
    r"^/api/[a-z0-9]+/(board|timing|replay|dvp|results|best_slip)$", r"^/api/[a-z0-9]+/player/[^/]+$",
    r"^/api/export/(picks|board)\.csv$")]
FRIEND_POST = [re.compile(p) for p in (r"^/api/slip/(corr|live)$",)]

_seen_written: dict[str, float] = {}


def is_local(request) -> bool:
    host = request.client.host if request.client else ""
    return host in LOCAL and not any(h in request.headers for h in PROXY_HEADERS)


def load() -> dict:
    return read_json(ACCESS_PATH, {"friends": {}}) or {"friends": {}}


def save(d: dict) -> None:
    write_json(ACCESS_PATH, d)
    os.chmod(ACCESS_PATH, 0o600)


def role_for(key: str) -> tuple[str | None, str | None]:
    """('owner', None), ('friend', name) or (None, None) for a key."""
    if not key:
        return None, None
    owner = env_get("PROPBOARD_ACCESS_KEY")
    if owner and secrets.compare_digest(key, owner):
        return "owner", None
    for name, f in load()["friends"].items():
        if not f.get("revoked") and secrets.compare_digest(key, f["key"]):
            return "friend", name
    return None, None


def friend_allowed(method: str, path: str) -> bool:
    rules = FRIEND_GET if method in ("GET", "HEAD") else FRIEND_POST if method == "POST" else []
    return any(r.match(path) for r in rules)


def touch(name: str) -> None:
    """Remember when a friend last used the board (written at most every 10 minutes)."""
    if time.time() - _seen_written.get(name, 0) < 600:
        return
    _seen_written[name] = time.time()
    d = load()
    if name in d["friends"]:
        d["friends"][name]["last_seen"] = now_iso()
        save(d)


def add_friend(name: str) -> str:
    d = load()
    key = secrets.token_urlsafe(18)
    d["friends"][name] = {"key": key, "added": now_iso(), "revoked": False}
    save(d)
    return key


def revoke_friend(name: str) -> bool:
    d = load()
    if name not in d["friends"]:
        return False
    d["friends"][name]["revoked"] = True
    save(d)
    return True


def login_link(key: str) -> str:
    base = (env_get("PROPBOARD_PUBLIC_URL") or "").rstrip("/")
    return f"{base}/login?key={key}" if base else f"/login?key={key}  (add your Funnel address in front)"

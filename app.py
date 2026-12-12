"""PropBoard web server: the API routes and the page."""

from __future__ import annotations

import asyncio
import re
from datetime import date, timedelta

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from alerts import credit_runway, env_get, env_set, health_report, telegram_send, watch_alerts
from board import build_board
import access
import lines
from core import ROOT, SETTINGS_PATH, STATE_PATH, UA, UI_PATH, clean_settings, fresh, get_settings, latest_credits, now_iso, read_json, sdir, sport_cfg, write_json
from feeds import _season_status, ensure_season, fetch_pp, fetch_props, get_logs, get_payouts, load_boxes, merge_box_stats
from grading import grade, replay, results, timing
from sched import scheduler
from slips import BANK_PATH, best_slip, settle_bankroll, slip_corr, slip_live
from sources import player_news
from sports import LINES_SPORTS, SPORTS


# ---------------------------------------------------------------- API
app = FastAPI(title="propboard")


OPEN_PATHS = ("/api/health", "/static/manifest.json", "/static/icon-192.png", "/static/icon-512.png",
              "/static/apple-touch-icon.png")


@app.middleware("http")
async def phone_access(request: Request, call_next):
    """This Mac is the owner. Other devices need a key once: yours (full access) or a friend's (view-only).

    Requests that came through a tunnel (Tailscale Funnel) are never treated as this Mac, even though the tunnel
    hands them over locally."""
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
    if access.is_local(request):
        request.state.role, request.state.friend = "owner", None
        return await call_next(request)
    if request.url.path in OPEN_PATHS:
        request.state.role, request.state.friend = None, None
        return await call_next(request)
    if request.url.path == "/login":
        given = request.query_params.get("key", "")
        role, _ = access.role_for(given)
        if role:
            resp = RedirectResponse("/", status_code=303)
            resp.set_cookie("pb_key", given, max_age=365 * 86400, httponly=True, samesite="strict",
                            secure=request.url.scheme == "https" or any(h in request.headers for h in access.PROXY_HEADERS))
            return resp
        return HTMLResponse("Wrong or missing key.", status_code=401)
    role, name = access.role_for(request.cookies.get("pb_key", ""))
    if role == "owner":
        request.state.role, request.state.friend = "owner", None
        return await call_next(request)
    if role == "friend":
        if not access.friend_allowed(request.method, request.url.path):
            return JSONResponse({"detail": "View-only access"}, status_code=403)
        access.touch(name)
        request.state.role, request.state.friend = "friend", name
        return await call_next(request)
    return HTMLResponse("<p style='font-family:sans-serif'>PropBoard is private. Ask the owner for an invite link.</p>",
                        status_code=401)


@app.get("/api/whoami")
async def whoami(request: Request):
    return {"role": getattr(request.state, "role", None), "name": getattr(request.state, "friend", None)}


@app.get("/api/config")
async def config():
    return {**{k: {"label": c["label"], "stats": c["stats"], "log_cols": c["log_cols"],
                "dvp_positions": c["dvp_positions"], "has_minutes": c["has_minutes"]} for k, c in SPORTS.items()}, **lines.config()}


@app.get("/api/{sport}/board")
async def board(sport: str):
    if sport in LINES_SPORTS:
        return lines.board(sport)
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
    if sport in LINES_SPORTS:
        return {"ok": True, **await lines.fetch(sport)}
    m = await fetch_pp(sport)
    asyncio.create_task(_after_refresh(sport))
    return {"ok": True, **m}


app.get("/api/{sport}/best_slip")(best_slip)


@app.get("/api/health")
async def health_api(full: bool = False):
    return {"ok": True, **({"issues": await health_report(), "credits": credit_runway()} if full else {})}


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
async def settings_get(request: Request):
    if getattr(request.state, "role", None) != "owner":  # friends: only what the slip builder needs
        st = get_settings()
        return {"settings": {"bankroll": 0, "kelly_fraction": st["kelly_fraction"], "max_stake_pct": st["max_stake_pct"],
                             "ud_payouts": st["ud_payouts"]}, "log": [], "credits": {}}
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

"""Telegram, injury and watchlist alerts, health check, digest, weekly report and backup."""

from __future__ import annotations

import asyncio
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx
from fastapi import HTTPException

from board import LAST_ROWS, build_board
from core import DATA, ESPN_SITE, PARLAY_KEY, ROOT, STATE_PATH, UA, UI_PATH, clean_player, get_settings, latest_credits, mean, norm_name, read_json, sched_log, sdir, write_json
from feeds import BOXES, fetch_pp, get_injuries, get_roster, load_boxes
from model import is_out, parse_ts
from slips import BANK_PATH, best_slip, settle_bankroll, slip_live
from sports import SPORTS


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
def sport_pull_cost(sport: str, meta: str, default: int) -> int:
    """Credits one pull of this sport costs: measured on the last pull, else estimated from its size."""
    m = read_json(sdir(sport) / meta, {}) or {}
    if m.get("cost"):
        return m["cost"]
    if meta == "pp_meta.json" and m.get("rows"):
        return -(-m["rows"] // 100)
    return default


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
        # Cost per pull differs a lot by sport (NBA's board is ~10x NBA 1Q's), so use each sport's last real pull.
        per_week = sum(len(c["times"]) * len(c["days"]) * sport_pull_cost(sp, meta, cost)
                       for sp, c in st["sports"].items() if c.get(key))
        need = round(per_week * days / 7)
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


def notify(title: str, body: str) -> None:
    """Local macOS notification (no network)."""
    import subprocess
    script = 'on run argv\ndisplay notification (item 2 of argv) with title (item 1 of argv) sound name "Glass"\nend run'
    try:
        subprocess.run(["osascript", "-e", script, title, body], timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        pass
    telegram_send(f"{title}\n{body}")

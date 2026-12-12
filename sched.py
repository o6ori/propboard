"""Background scheduler: refreshes, grading, alerts and backups on their timers."""

from __future__ import annotations

import asyncio
import time
from datetime import date, datetime, timedelta, timezone

import httpx
from fastapi import HTTPException

from alerts import (active_sports, default_backup_dir, fmt_pick, health_check, injury_watch, live_updates, notify,
                    run_backup, send_digest, sport_pull_cost, telegram_poll, watch_alerts, weekly_report)
from board import build_board
from core import DATA, STATE_PATH, fresh, get_settings, latest_credits, read_json, sched_log, sdir, write_json
from feeds import fetch_pp, fetch_props
from grading import calibrate, grade, tune
from model import parse_ts
from sports import SPORTS


def due_now(c: dict, t: str) -> tuple[bool, bool]:
    """(odds, pp) due at slot t. PrizePicks follows its own pp_times when set, else the shared times."""
    pp_times = c.get("pp_times") or c["times"]
    return bool(c["odds"] and t in c["times"]), bool(c["pp"] and t in pp_times)


async def run_scheduled(sport: str, st: dict, state: dict, odds: bool = True, pp: bool = True) -> None:
    c, label = st["sports"][sport], SPORTS[sport]["label"]
    if c["odds"] and odds:
        left = latest_credits("props_meta.json")
        if left is not None and left - 5 < st["reserve_parlay"]:
            sched_log(state, f"{label}: skipped odds, {left} ParlayAPI credits left (reserve {st['reserve_parlay']})")
        else:
            try:
                m = await fetch_props(sport)
                sched_log(state, f"{label}: odds refreshed, {m['credits_remaining']} ParlayAPI credits left")
            except HTTPException as e:
                sched_log(state, f"{label}: odds not refreshed: {e.detail}")
    if c["pp"] and pp:
        left = latest_credits("pp_meta.json")
        cost = sport_pull_cost(sport, "pp_meta.json", 6)
        if cost and left is not None and left - cost < st["reserve_pp"]:
            sched_log(state, f"{label}: skipped PrizePicks, {left} credits left, a pull costs about {cost} "
                             f"(reserve {st['reserve_pp']})")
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
                for t in sorted(set(c["times"]) | set(c.get("pp_times") or [])):
                    do_odds, do_pp = due_now(c, t)
                    if not (do_odds or do_pp):
                        continue
                    slot = now.replace(hour=int(t[:2]), minute=int(t[3:]), second=0, microsecond=0)
                    key = f"{sport}|{now.date()}|{t}"
                    if slot <= now < slot + timedelta(minutes=30) and key not in ran:
                        ran[key] = time.time()
                        write_json(STATE_PATH, state)
                        await run_scheduled(sport, st, state, odds=do_odds, pp=do_pp)
            cutoff = time.time() - 8 * 86400
            # Keep `ran` pointing at the dict that gets saved, or the digest/backup/report marks are lost.
            state["ran"] = ran = {k: v for k, v in ran.items() if v > cutoff}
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

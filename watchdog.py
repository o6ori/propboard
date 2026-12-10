"""PropBoard watchdog: run by launchd every 10 minutes. Sends one Telegram message when the server stops
answering (two failed checks in a row) and one when it's back. Standard library only."""
import json
import pathlib
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
STATE = ROOT / "data" / "watchdog.json"


def env() -> dict:
    out = {}
    for line in (ROOT / ".env").read_text().splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def send(text: str) -> None:
    e = env()
    tok, chat = e.get("TELEGRAM_BOT_TOKEN"), e.get("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        return
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data=data, timeout=15)
    except OSError:
        pass


def main() -> None:
    st = json.loads(STATE.read_text()) if STATE.exists() else {"fails": 0, "down_sent": False}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8790/api/health", timeout=15) as r:
            ok = r.status == 200
    except OSError:
        ok = False
    if ok:
        if st.get("down_sent"):
            send("✅ PropBoard is back up.")
        st = {"fails": 0, "down_sent": False}
    else:
        st["fails"] = st.get("fails", 0) + 1
        if st["fails"] >= 2 and not st.get("down_sent"):
            send("🔴 PropBoard isn't answering on this Mac (checked twice, 10 minutes apart). "
                 "Alerts, grading and Telegram commands are paused. It restarts on its own; if this lasts, "
                 "check that the Mac is awake.")
            st["down_sent"] = True
    STATE.write_text(json.dumps(st))


if __name__ == "__main__":
    main()

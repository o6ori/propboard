"""Manage friends' view-only access to PropBoard.

    uv run python friends.py add NAME      make an invite link for NAME (send it to them privately)
    uv run python friends.py list          who has access and when they last used it
    uv run python friends.py remove NAME   cut NAME off (their link stops working at once)
    uv run python friends.py link NAME     show NAME's invite link again
"""

from __future__ import annotations

import sys

import access


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[1] not in ("add", "list", "remove", "link"):
        print(__doc__)
        return 1
    cmd, name = argv[1], " ".join(argv[2:]).strip()
    d = access.load()["friends"]
    if cmd == "list":
        if not d:
            print("No friends added yet.")
        for n, f in sorted(d.items()):
            state = "REMOVED" if f.get("revoked") else "active"
            print(f"{n:20} {state:8} added {f['added'][:10]}  last used {(f.get('last_seen') or 'never')[:16]}")
        return 0
    if not name:
        print("Give a name, e.g. friends.py add Jordan")
        return 1
    if cmd == "add":
        if name in d and not d[name].get("revoked"):
            print(f"{name} already has access. Their link: {access.login_link(d[name]['key'])}")
            return 0
        print(f"Invite link for {name} (send privately; anyone with it gets view-only access):")
        print(access.login_link(access.add_friend(name)))
        return 0
    if cmd == "link":
        if name not in d or d[name].get("revoked"):
            print(f"{name} has no active access.")
            return 1
        print(access.login_link(d[name]["key"]))
        return 0
    if access.revoke_friend(name):
        print(f"Removed {name}. Their link no longer works.")
        return 0
    print(f"No friend named {name}.")
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

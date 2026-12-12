"""Who can do what: owner, view-only friends, strangers, and visitors arriving through a tunnel.
Run: uv run python -m unittest discover tests"""
import pathlib
import sys
import tempfile
import types
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import access  # noqa: E402
import app as server  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

OWNER_KEY = "owner-secret-key"


class AccessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self._saved = (access.ACCESS_PATH, access.env_get)
        access.ACCESS_PATH = pathlib.Path(self.tmp.name) / "access.json"
        access.env_get = lambda k: OWNER_KEY if k == "PROPBOARD_ACCESS_KEY" else ""
        self.friend_key = access.add_friend("Jordan")
        self.client = TestClient(server.app)  # no `with`: the background scheduler is not started

    def tearDown(self):
        access.ACCESS_PATH, access.env_get = self._saved
        self.tmp.cleanup()

    def as_(self, key):
        self.client.cookies.clear()
        if key:
            self.client.cookies.set("pb_key", key)
        return self.client

    def test_tunnel_visitors_are_not_this_mac(self):
        req = types.SimpleNamespace(client=types.SimpleNamespace(host="127.0.0.1"), headers={})
        self.assertTrue(access.is_local(req))
        req.headers = {"tailscale-funnel-request": "?1"}
        self.assertFalse(access.is_local(req))
        req.headers = {"x-forwarded-for": "203.0.113.9"}
        self.assertFalse(access.is_local(req))

    def test_stranger_is_turned_away(self):
        self.assertEqual(self.as_(None).get("/api/whoami").status_code, 401)
        self.assertEqual(self.as_("wrong").get("/api/whoami").status_code, 401)

    def test_login_link_sets_the_key(self):
        r = self.as_(None).get(f"/login?key={self.friend_key}", follow_redirects=False)
        self.assertEqual(r.status_code, 303)
        self.assertIn("pb_key", r.headers.get("set-cookie", ""))
        self.assertEqual(self.as_(None).get("/login?key=nope").status_code, 401)

    def test_owner_and_friend_roles(self):
        self.assertEqual(self.as_(OWNER_KEY).get("/api/whoami").json()["role"], "owner")
        me = self.as_(self.friend_key).get("/api/whoami").json()
        self.assertEqual((me["role"], me["name"]), ("friend", "Jordan"))

    def test_friend_cannot_spend_credits_or_touch_private_things(self):
        c = self.as_(self.friend_key)
        for method, path in [("POST", "/api/nba/refresh"), ("POST", "/api/nba/refresh_pp"), ("GET", "/api/bankroll"),
                             ("POST", "/api/bankroll"), ("POST", "/api/settings"), ("GET", "/api/telegram"),
                             ("POST", "/api/telegram"), ("GET", "/api/ui"), ("POST", "/api/ui"),
                             ("GET", "/api/export/bankroll.csv")]:
            self.assertEqual(c.request(method, path).status_code, 403, f"{method} {path}")

    def test_friend_gets_stripped_settings(self):
        st = self.as_(self.friend_key).get("/api/settings").json()
        self.assertEqual(st["settings"]["bankroll"], 0)
        self.assertNotIn("sports", st["settings"])
        self.assertEqual(st["log"], [])

    def test_removed_friend_is_cut_off(self):
        access.revoke_friend("Jordan")
        self.assertEqual(self.as_(self.friend_key).get("/api/whoami").status_code, 401)

    def test_allowlist(self):
        self.assertTrue(access.friend_allowed("GET", "/api/nhl/board"))
        self.assertTrue(access.friend_allowed("POST", "/api/slip/corr"))
        self.assertFalse(access.friend_allowed("POST", "/api/nhl/board"))
        self.assertFalse(access.friend_allowed("GET", "/api/bankroll"))
        self.assertFalse(access.friend_allowed("DELETE", "/api/nhl/board"))


if __name__ == "__main__":
    unittest.main()

"""Tests for the parts of PropBoard where a bug costs money: hit rates, grading, payouts, bankroll settling,
slip math and calibration. Run: uv run python -m unittest discover tests

Everything runs against a throwaway data folder; the real data/ is never touched."""
import asyncio
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import core, feeds, grading, model, slips  # noqa: E401,E402

PAYOUTS = [
    {"entry_type": "power", "picks": 2, "payouts": [{"hits": 2, "multiplier": 3}]},
    {"entry_type": "power", "picks": 3, "payouts": [{"hits": 3, "multiplier": 6}]},
    {"entry_type": "flex", "picks": 3, "payouts": [{"hits": 3, "multiplier": 3}, {"hits": 2, "multiplier": 1}]},
]


class TempData(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = pathlib.Path(self.tmp.name)
        self._saved = (core.DATA, slips.BANK_PATH, slips.get_payouts)
        core.DATA = root
        slips.BANK_PATH = root / "bankroll.json"

        async def fake_payouts():
            return PAYOUTS
        slips.get_payouts = fake_payouts

    def tearDown(self):
        core.DATA, slips.BANK_PATH, slips.get_payouts = self._saved
        self.tmp.cleanup()

    def pick_record(self, pid, outcome, start="2026-12-01T00:00:00Z"):
        f = core.sdir("nba", "picks") / f"{start[:10]}.json"
        d = json.loads(f.read_text()) if f.exists() else {}
        d[pid] = {"start": start, "outcome": outcome}
        f.write_text(json.dumps(d))

    def entry(self, typ, legs, stake=10.0):
        book = {"entries": [{"id": "e1", "type": typ, "stake": stake, "status": "pending", "created": "2026-12-01",
                             "legs": [{"sport": "nba", "pick_id": pid, "side": side, "start": "2026-12-01T00:00:00Z",
                                       "player": pid, "stat": "PTS", "line": 10.5} for pid, side in legs]}]}
        slips.BANK_PATH.write_text(json.dumps(book))
        return asyncio.run(slips.settle_bankroll())["entries"][0]


class HitRates(unittest.TestCase):
    def test_push_left_out(self):
        self.assertEqual(model.hit_rate([3, 2, 1, 2], 2), {"hits": 1, "n": 2, "pct": 50})

    def test_all_pushes(self):
        self.assertIsNone(model.hit_rate([2, 2], 2))

    def test_half_line(self):
        self.assertEqual(model.hit_rate([11, 10, 12], 10.5)["hits"], 2)

    def test_models_in_range(self):
        p = model.p_over_poisson(2.0, 2)
        self.assertTrue(0 < p < 1)
        self.assertAlmostEqual(model.p_over_normal(20, 5, 20), .5, places=2)


class Grading(TempData):
    def test_leg_results(self):
        self.pick_record("a", "over")
        self.pick_record("b", "under")
        self.pick_record("c", "push")
        leg = lambda pid, side: {"sport": "nba", "pick_id": pid, "side": side, "start": "2026-12-01T00:00:00Z"}  # noqa: E731
        self.assertEqual(slips._leg_result(leg("a", "O")), "win")
        self.assertEqual(slips._leg_result(leg("a", "U")), "loss")
        self.assertEqual(slips._leg_result(leg("b", "U")), "win")
        self.assertEqual(slips._leg_result(leg("c", "O")), "void")

    def test_ungraded_old_leg_voids(self):
        leg = {"sport": "nba", "pick_id": "zz", "side": "O", "start": "2026-01-01T00:00:00Z"}
        self.assertEqual(slips._leg_result(leg), "void")


class Bankroll(TempData):
    def test_power_win(self):
        self.pick_record("a", "over"); self.pick_record("b", "over")
        e = self.entry("power", [("a", "O"), ("b", "O")])
        self.assertEqual((e["status"], e["payout"]), ("settled", 30.0))

    def test_power_loss(self):
        self.pick_record("a", "over"); self.pick_record("b", "under")
        e = self.entry("power", [("a", "O"), ("b", "O")])
        self.assertEqual(e["payout"], 0.0)

    def test_flex_two_of_three(self):
        for pid, out in (("a", "over"), ("b", "over"), ("c", "under")):
            self.pick_record(pid, out)
        e = self.entry("flex", [("a", "O"), ("b", "O"), ("c", "O")])
        self.assertEqual((e["hits"], e["payout"]), (2, 10.0))

    def test_void_shrinks_entry(self):
        # 3-pick power with one push becomes a 2-pick power
        for pid, out in (("a", "over"), ("b", "over"), ("c", "push")):
            self.pick_record(pid, out)
        e = self.entry("power", [("a", "O"), ("b", "O"), ("c", "O")])
        self.assertEqual((e["voids"], e["payout"]), (1, 30.0))

    def test_refund_below_two_legs(self):
        self.pick_record("a", "over"); self.pick_record("b", "push")
        e = self.entry("power", [("a", "O"), ("b", "O")])
        self.assertEqual(e["payout"], 10.0)

    def test_pending_until_graded(self):
        self.pick_record("a", "over")
        book = {"entries": [{"id": "e1", "type": "power", "stake": 10, "status": "pending", "created": "2026-12-01",
                             "legs": [{"sport": "nba", "pick_id": "a", "side": "O", "start": "2026-12-01T00:00:00Z"},
                                      {"sport": "nba", "pick_id": "new", "side": "O", "start": "2099-01-01T00:00:00Z"}]}]}
        slips.BANK_PATH.write_text(json.dumps(book))
        self.assertEqual(asyncio.run(slips.settle_bankroll())["entries"][0]["status"], "pending")


class SlipMath(unittest.TestCase):
    def test_hits_dist(self):
        d = slips._hits_dist([.5, .5])
        self.assertEqual([round(x, 3) for x in d], [.25, .5, .25])
        self.assertAlmostEqual(sum(slips._hits_dist([.6, .7, .55, .8])), 1.0)

    def test_ev(self):
        d = slips._hits_dist([.6, .6])
        self.assertAlmostEqual(slips._ev(d, PAYOUTS[0]), .36 * 3 - 1)

    def test_corr_dist_independent_matches_exact(self):
        ps = [.6, .55, .7]
        R = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        exact, sim = slips._hits_dist(ps), slips._corr_dist(ps, R, sims=20000)
        for a, b in zip(exact, sim):
            self.assertAlmostEqual(a, b, delta=.015)

    def test_positive_correlation_raises_all_hit(self):
        ps = [.6, .6]
        ind = slips._corr_dist(ps, [[1, 0], [0, 1]], sims=20000)[-1]
        pos = slips._corr_dist(ps, [[1, .4], [.4, 1]], sims=20000)[-1]
        self.assertGreater(pos, ind + .02)


class Calibration(unittest.TestCase):
    def test_no_curve_is_identity(self):
        self.assertEqual(model.calib_p({}, "books", .63), .63)

    def test_overconfident_pulled_down_and_monotonic(self):
        pairs = [(.7, i % 10 < 6) for i in range(2000)] + [(.55, i % 100 < 55) for i in range(2000)]
        calib = {"nobooks": model.fit_calib(pairs)}
        self.assertLess(model.calib_p(calib, "nobooks", .7), .68)
        ys = [model.calib_p(calib, "nobooks", .5 + i / 100) for i in range(50)]
        self.assertEqual(ys, sorted(ys))

    def test_never_much_above_stated(self):
        curve = model.fit_calib([(.6, True)] * 3000)
        self.assertLessEqual(model.calib_p({"x": curve}, "x", .6), .62 + 1e-9)


class FirstQuarter(unittest.TestCase):
    def test_parse_q1(self):
        js = {"header": {"competitions": [{"date": "2026-12-01T00:30Z", "competitors": [
                  {"homeAway": "home", "team": {"id": "1", "abbreviation": "GS"}},
                  {"homeAway": "away", "team": {"id": "2", "abbreviation": "NO"}}]}]},
              "plays": [
                  {"period": {"number": 1}, "scoringPlay": True, "scoreValue": 3, "text": "A makes three (B assists)",
                   "type": {"text": "Jump Shot"}, "participants": [{"athlete": {"id": "a"}}, {"athlete": {"id": "b"}}]},
                  {"period": {"number": 1}, "scoringPlay": False, "scoreValue": 0, "text": "B defensive rebound",
                   "type": {"text": "Defensive Rebound"}, "participants": [{"athlete": {"id": "b"}}]},
                  {"period": {"number": 2}, "scoringPlay": True, "scoreValue": 2, "text": "A makes layup",
                   "type": {"text": "Layup"}, "participants": [{"athlete": {"id": "a"}}]}]}
        box = {"GS": [{"id": "a", "dnp": False}, {"id": "b", "dnp": False}, {"id": "c", "dnp": True}]}
        g = feeds._parse_q1(js, box)
        self.assertEqual(g["players"]["a"], {"team": "GS", "PTS": 3, "REB": 0, "AST": 0, "3PM": 1, "PRA": 3})
        self.assertEqual(g["players"]["b"]["PRA"], 2)  # 1 assist + 1 rebound
        self.assertNotIn("c", g["players"])  # did not play
        self.assertEqual((g["home"], g["teams"]), ("GS", ["GS", "NO"]))


class Timing(TempData):
    def test_moves_against_our_side(self):
        recs = {f"p{i}": {"start": "2026-12-05T00:00:00Z", "actual": 12 if i % 2 else 9,
                          "snaps": [{"t": "2026-12-04T08:00:00Z", "line": 10.5, "cons": 11.5, "side": "O", "p": 60},
                                    {"t": "2026-12-04T22:00:00Z", "line": 11.5, "cons": 11.5, "side": "O", "p": 55}]}
                for i in range(40)}
        (core.sdir("nba", "picks") / "2026-12-05.json").write_text(json.dumps(recs))
        t = grading.timing("nba", 3650)
        self.assertEqual(t["moves"]["against_pct"], 100.0)
        self.assertIn("play early", t["advice"])
        b = {x["label"]: x for x in t["buckets"]}
        self.assertEqual((b["12–24h before"]["n"], b["12–24h before"]["pct"]), (40, 50.0))


class ModelScore(TempData):
    def write(self, picks):
        recs = {f"p{i}": {"start": "2026-12-05T00:00:00Z", "stat": "PTS", "line": 10.5, "outcome": out,
                          "pick": {"side": "O", "p": p, "src": "projection"}} for i, (p, out) in enumerate(picks)}
        (core.sdir("nba", "picks") / "2026-12-05.json").write_text(json.dumps(recs))

    def test_honest_percentages_beat_a_coin_flip(self):
        self.write([(80, "over")] * 8 + [(80, "under")] * 2)  # said 80%, hit 80%
        s = grading.results("nba", 3650)["score"]
        self.assertAlmostEqual(s["brier"], .16, places=4)
        self.assertGreater(s["skill"], 0)

    def test_overconfidence_scores_below_a_coin_flip(self):
        self.write([(80, "over")] * 5 + [(80, "under")] * 5)  # said 80%, hit 50%
        self.assertLess(grading.results("nba", 3650)["score"]["skill"], 0)


class Devig(unittest.TestCase):
    def test_even_pair_is_fifty_fifty(self):
        self.assertAlmostEqual(core.devig(-115, -115), .5, places=6)

    def test_shin_gives_favorite_a_bit_more_than_plain(self):
        po, pu = core.american_to_prob(-200), core.american_to_prob(160)
        plain = po / (po + pu)
        self.assertGreater(core.devig(-200, 160), plain)
        self.assertLess(core.devig(-200, 160), plain + .02)
        self.assertAlmostEqual(core.devig(-200, 160) + core.devig(160, -200), 1, places=6)


class RecencyAverage(unittest.TestCase):
    def test_constant_series_is_its_mean(self):
        self.assertAlmostEqual(model.ewma([7.0] * 20), 7.0)

    def test_leans_toward_recent_games(self):
        series = [20.0] * 5 + [10.0] * 30  # newest first: a recent hot streak
        self.assertGreater(model.ewma(series), sum(series) / len(series))
        self.assertLess(model.ewma(series), 20.0)

    def test_half_life(self):
        self.assertAlmostEqual(model.ewma([1.0] + [0.0] * 11 + [1.0], half_life=12), 1.5 / sum(.5 ** (i / 12) for i in range(13)))


class CountModel(unittest.TestCase):
    def test_nb_equals_poisson_without_extra_spread(self):
        self.assertAlmostEqual(model.p_over_nb(2.2, 2.2, 1.5), model.p_over_poisson(2.2, 1.5), places=9)

    def test_extra_spread_pulls_toward_the_tails(self):
        # mean 2.5, line 2.5: more spread means more 0-1 games and more 4+ games
        self.assertLess(model.p_over_nb(2.5, 5.0, 2.5), model.p_over_poisson(2.5, 2.5))
        self.assertGreater(model.p_over_nb(2.5, 5.0, 5.5), model.p_over_poisson(2.5, 5.5))

    def test_whole_number_line_drops_pushes(self):
        p = model.p_over_nb(2.0, 3.0, 2)
        self.assertTrue(0 < p < 1)


class SharpBooks(unittest.TestCase):
    def test_sharp_book_counts_more(self):
        books = [{"book": "novig", "over": -150, "under": 130}, {"book": "bovada", "over": 110, "under": -130}]
        plain = sum(core.devig(b["over"], b["under"]) for b in books) / 2
        self.assertGreater(feeds.wfair(books), plain + .01)  # pulled toward the sharp exchange's number


if __name__ == "__main__":
    unittest.main()

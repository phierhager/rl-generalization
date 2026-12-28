from random import Random
import unittest

from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import Family
from wide_transfer.hazard_screen_evaluation import Evaluation
from wide_transfer.hazard_screen_study import validate
from wide_transfer.hazard_screen_transfer import ScoutEpisode, select


class Fixture:
    def __init__(self, _family, regime, _switch, seed):
        self.interface = EnvelopeInterface(16, 0, (0, 1, 2, 3), (0, 1, 2, 3), 0, (), fixed_retreat=.25,
                                           early_exit_floor=.25 if regime != "unspecified" else None, terminal_rewards_only=True)
        self.spent = self.blocked = 0
        self.raw = 0.
        self.random = Random(seed)

    def reset(self):
        self.spent += 1
        self.bad = self.random.random() < .08
        return 0

    def step(self, action):
        self.spent += 1
        self.raw = (.25, .50, .76, 0. if self.bad else 1.)[action]
        return action, Outcome(0, max(.25, self.raw), 0, True)

    def truncate(self):
        pass

    def close(self):
        pass


class HazardScreenTests(unittest.TestCase):
    def test_rank_uses_changed_decisions_and_keeps_scouting_order_as_tie_break(self):
        untouched = [ScoutEpisode(.60, False)] * 10
        safe = [ScoutEpisode(.70, True)] * 10
        high = [ScoutEpisode(1., True)] * 9 + [ScoutEpisode(0., True)]
        evidence = {"unchanged": untouched, "risky": high, "safe": safe, "equivalent": safe}
        self.assertEqual(select(evidence, .25), {"mean_return": "risky", "raw_harm_screen": "safe"})
        self.assertEqual(select({"unchanged": untouched}, .25), dict.fromkeys(("mean_return", "raw_harm_screen"), "unchanged"))
        self.assertEqual(select({}, .25), dict.fromkeys(("mean_return", "raw_harm_screen")))

    def test_paired_runtime_rejects_harm_despite_the_paid_floor(self):
        panel = Evaluation("hazard-screen-fixture", {"test": Family(16), "control": Family(16, qualified=False)},
                           lambda family: ("stationary",) if family == "test" else ("unspecified", "misdeclared"),
                           Fixture, lambda _: Controller(Representation(), 0, {(0,): (1,) * 16}),
                           lambda *_: Controller(Representation(), 0, {(0,): (2,) * 16}),
                           lambda family, _: .25 if family == "test" else None, lambda native, _: native.raw)
        row = panel.case("test", "stationary", 804)
        validate(panel, row, ("test", "stationary", 804))
        plain, screened = (row["arms"][name] for name in ("mean_return", "raw_harm_screen"))
        self.assertEqual(plain["template"], (0, 1, 3))
        self.assertEqual(screened["template"], (0, 1, 2))
        self.assertEqual(plain["audit_start"], screened["audit_start"])
        self.assertFalse(plain["paid"] or screened["paid"])
        self.assertFalse(plain["gates"]["final"]["approved"])
        self.assertTrue(screened["gates"]["final"]["approved"])
        for law in panel.regimes("control"):
            row = panel.case("control", law, 804)
            validate(panel, row, ("control", law, 804))
            self.assertTrue(all(arm["refused"] and arm["spent"] == 0 for arm in row["arms"].values()))

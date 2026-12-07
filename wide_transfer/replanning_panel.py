"""Register a new reversible graph and a continuous lander without tuning the learner."""

from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.native_lander import HORIZON as LANDER_HORIZON
from wide_transfer.native_lander import ContinuousLander
from wide_transfer.native_rings import HORIZON as RINGS_HORIZON
from wide_transfer.native_rings import HungarianRings
from wide_transfer.panel import FALLBACK, REGIMES


FAMILIES = {"hungarian_rings": Family(RINGS_HORIZON), "continuous_lander": Family(LANDER_HORIZON),
            "lander_unprotected": Family(LANDER_HORIZON, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class ReplanningEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, source):
        spec = FAMILIES[family]
        if family == "hungarian_rings":
            self.task = HungarianRings(source)
            features, feedback = 0, ()
            early_floor = 1.0
        else:
            self.task = ContinuousLander(source, spec.qualified, spec.baseline)
            features, feedback = self.task.encoder.features, self.task.feedback
            early_floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        actions = (*self.task.actions, FALLBACK)
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features, feedback,
                                           fixed_retreat=spec.baseline, early_exit_floor=early_floor,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

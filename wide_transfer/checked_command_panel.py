"""Register new continuous, partially observed, and adversarial decision tasks."""

from random import Random

from wide_transfer.checked_command_native_games import NIM_HORIZON, SEAQUEST_HORIZON, NimTask, SeaquestTask
from wide_transfer.checked_command_native_lqr import LQR_HORIZON, LqrTask
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES


FAMILIES = {"procedural_lqr": Family(LQR_HORIZON), "seaquest": Family(SEAQUEST_HORIZON),
            "open_spiel_nim": Family(NIM_HORIZON), "nim_unprotected": Family(NIM_HORIZON, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def enforced_floor(family, _regime):
    spec = FAMILIES[family]
    return spec.baseline if spec.qualified else None


def oracle_upper(_family, _regime, _draw):
    return 1.0


class NativeEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        factory = {"procedural_lqr": LqrTask, "seaquest": SeaquestTask, "open_spiel_nim": NimTask,
                   "nim_unprotected": NimTask}[family]
        self.task = factory(Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        features = self.task.encoder.features if hasattr(self.task, "encoder") else 0
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, features,
                                           getattr(self.task, "feedback", ()), fixed_retreat=spec.baseline,
                                           early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

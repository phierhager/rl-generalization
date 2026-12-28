"""Register held-out board play, gyroscopic control, and delayed collateral allocation."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer import checked_progress_gyroscope as gyroscope
from wide_transfer import checked_progress_market as market
from wide_transfer import checked_progress_othello as othello
from wide_transfer.checked_progress_evaluation import CheckedProgressEvaluation
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_checked_progress import verify


NAMESPACE = "external-checked-progress"
FAMILIES = {
    "open_spiel_othello": Family(othello.HORIZON),
    "gyroscopic_pointing": Family(gyroscope.HORIZON),
    "latent_collateral_allocation": Family(market.HORIZON),
    "collateral_unprotected": Family(market.HORIZON, qualified=False),
}
SHARDS = {family: 64 if spec.qualified else 8 for family, spec in FAMILIES.items()}
FACTORIES = {
    "open_spiel_othello": othello.Othello,
    "gyroscopic_pointing": gyroscope.Gyroscope,
    "latent_collateral_allocation": market.CollateralAllocation,
    "collateral_unprotected": market.CollateralAllocation,
}
WITNESSES = {
    "open_spiel_othello": othello.OthelloWitness,
    "gyroscopic_pointing": gyroscope.GyroscopeWitness,
    "latent_collateral_allocation": market.AllocationWitness,
}
SOURCES = (
    ".github/workflows/wide-transfer-checked-progress-panel.yml",
    "WIDE_TRANSFER_CHECKED_PROGRESS_PANEL.md",
    "wide_transfer/checked-progress-native-requirements.txt",
    "wide_transfer/checked_progress_panel.py",
    "wide_transfer/checked_progress_gyroscope.py",
    "wide_transfer/checked_progress_market.py",
    "wide_transfer/checked_progress_othello.py",
    "wide_transfer/evidence_frontier_report.py",
    "wide_transfer/evidence_frontier_report_source.py",
)
MANIFEST = ROOT / "wide_transfer" / "checked-progress-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def enforced_floor(family, _regime):
    spec = FAMILIES[family]
    return spec.baseline if spec.qualified else None


class NativeEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.task = FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("a command overlaps the registered retreat action")
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None


def feasible_values(family, regime, seed, count):
    native = NativeEpisodes(family, regime, 0, seed)
    try:
        checked = CheckedTrials(native)
        values = []
        for _ in range(count):
            checked.reset()
            policy = WITNESSES[family](native.task, regime)
            for _ in range(checked.interface.horizon - 1):
                _, outcome = checked.step(policy.action())
                if outcome.done:
                    break
            if not outcome.done or native.blocked:
                raise ValueError("a public witness exceeded its action or horizon envelope")
            values.append(outcome.reward)
        return values
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    return mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS)), 1.


PANEL = CheckedProgressEvaluation(NAMESPACE, FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the external checked progress task registration has changed")
    return file_hash(MANIFEST)

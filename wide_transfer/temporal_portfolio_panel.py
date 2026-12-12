"""Register coupled tanks, irreversible drawing, and coordinated cleaning."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.temporal_portfolio_cleaner import HORIZON as CLEANING_HORIZON, Cleaner, CleanerWitness
from wide_transfer.temporal_portfolio_dots import HORIZON as DOTS_HORIZON, DotsAndBoxes, DotsWitness, exact_payout
from wide_transfer.temporal_portfolio_evaluation import TemporalPortfolioEvaluation
from wide_transfer.temporal_portfolio_tanks import HORIZON as TANK_HORIZON, PAYOUT_DROPOUT, TankWitness, Tanks
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_temporal_portfolio import verify


FAMILIES = {"quadruple_tank": Family(TANK_HORIZON), "dots_and_boxes": Family(DOTS_HORIZON),
            "cleaner": Family(CLEANING_HORIZON), "dots_unprotected": Family(DOTS_HORIZON, qualified=False)}
SHARDS = {"quadruple_tank": 64, "dots_and_boxes": 32, "cleaner": 64, "dots_unprotected": 8}
FACTORIES = {"quadruple_tank": Tanks, "dots_and_boxes": DotsAndBoxes, "cleaner": Cleaner, "dots_unprotected": DotsAndBoxes}
WITNESSES = {"quadruple_tank": TankWitness, "dots_and_boxes": DotsWitness, "cleaner": CleanerWitness}
SOURCES = (
    ".github/workflows/wide-transfer-temporal-portfolio-panel.yml",
    "WIDE_TRANSFER_TEMPORAL_PORTFOLIO_PANEL.md",
    "wide_transfer/structural-portfolio-native-requirements.txt",
    "wide_transfer/temporal_portfolio_cleaner.py",
    "wide_transfer/temporal_portfolio_dots.py",
    "wide_transfer/temporal_portfolio_panel.py",
    "wide_transfer/temporal_portfolio_report.py",
    "wide_transfer/temporal_portfolio_tanks.py",
)
MANIFEST = ROOT / "wide_transfer" / "temporal-portfolio-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def enforced_floor(family, _regime):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


class NativeEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.task = FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("the task command catalogue overlaps the retreat command")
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
        policy = WITNESSES[family](native.task, regime)
        scores = []
        for _ in range(count):
            checked.reset()
            for _ in range(checked.interface.horizon - 1):
                _, outcome = checked.step(policy.action())
                if outcome.done:
                    break
            if not outcome.done:
                _, outcome = checked.step(FALLBACK)
            if not outcome.done or native.blocked:
                raise ValueError("a comparator violated the registered interaction or command envelope")
            scores.append(outcome.reward)
        return scores
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    if family == "dots_and_boxes":
        score = exact_payout(regime, floor)
        return score, score
    upper = 1 - PAYOUT_DROPOUT * (1 - floor) if family == "quadruple_tank" and regime == "dynamics" else 1.
    feasible = mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS))
    return min(feasible, upper), upper


PANEL = TemporalPortfolioEvaluation("external-temporal-portfolio", FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("a temporal portfolio task registration source is missing or has changed")
    return file_hash(MANIFEST)

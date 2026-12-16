"""Register geometric commitments, private bidding, and continuous vehicle control."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.structural_portfolio_car_racing import HORIZON as RACING_HORIZON, CarRacing, RacingWitness
from wide_transfer.structural_portfolio_evaluation import StructuralPortfolioEvaluation
from wide_transfer.structural_portfolio_flatpack import HORIZON as PACKING_HORIZON, FlatPack, PackingWitness
from wide_transfer.structural_portfolio_liars_dice import HORIZON as DICE_HORIZON, DiceWitness, LiarsDice, exact_payout
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_structural_portfolio import verify


FAMILIES = {"flat_pack": Family(PACKING_HORIZON), "liars_dice": Family(DICE_HORIZON),
            "car_racing": Family(RACING_HORIZON), "dice_unprotected": Family(DICE_HORIZON, qualified=False)}
SHARDS = {"flat_pack": 64, "liars_dice": 32, "car_racing": 64, "dice_unprotected": 8}
FACTORIES = {"flat_pack": FlatPack, "liars_dice": LiarsDice, "car_racing": CarRacing, "dice_unprotected": LiarsDice}
WITNESSES = {"flat_pack": PackingWitness, "liars_dice": DiceWitness, "car_racing": RacingWitness}
SOURCES = (
    ".github/workflows/wide-transfer-structural-portfolio-panel.yml",
    "WIDE_TRANSFER_STRUCTURAL_PORTFOLIO_PANEL.md",
    "wide_transfer/structural-portfolio-native-requirements.txt",
    "wide_transfer/structural_portfolio_car_racing.py",
    "wide_transfer/structural_portfolio_flatpack.py",
    "wide_transfer/structural_portfolio_liars_dice.py",
    "wide_transfer/structural_portfolio_panel.py",
    "wide_transfer/structural_portfolio_report.py",
)
MANIFEST = ROOT / "wide_transfer" / "structural-portfolio-panel-lock.json"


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
            raise ValueError("the native command catalogue overlaps the reference command")
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None


def feasible_values(family, regime, seed, count):
    environment = NativeEpisodes(family, regime, 0, seed)
    try:
        world = CheckedTrials(environment)
        policy = WITNESSES[family](environment.task, regime)
        values = []
        for _ in range(count):
            world.reset()
            for _ in range(world.interface.horizon - 1):
                _, outcome = world.step(policy.action())
                if outcome.done:
                    break
            if not outcome.done:
                _, outcome = world.step(FALLBACK)
            if not outcome.done or environment.blocked:
                raise ValueError("a native witness violated the registered command interface or cutoff")
            values.append(outcome.reward)
        return values
    finally:
        environment.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    if family == "liars_dice":
        value = exact_payout(regime, floor)
        return value, value
    return mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS)), 1.


PANEL = StructuralPortfolioEvaluation("external-structural-portfolio", FAMILIES, NativeEpisodes,
                                      regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("a structural portfolio task registration source is missing or has changed")
    return file_hash(MANIFEST)

"""Register native two-link balance, hidden fleets, and irreversible assignments."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.certified_feedback_switch_evaluation import FeedbackSwitchEvaluation
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.relative_feedback_battleship import HORIZON as FLEET_HORIZON, Battleship, FleetWitness, complete_fleet_upper
from wide_transfer.relative_feedback_double_pendulum import HORIZON as BALANCE_HORIZON, BalanceWitness, DoublePendulum
from wide_transfer.relative_feedback_sudoku import HORIZON as PUZZLE_HORIZON, PuzzleWitness, Sudoku
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_relative_feedback import verify


FAMILIES = {"double_pendulum": Family(BALANCE_HORIZON), "battleship": Family(FLEET_HORIZON),
            "sudoku": Family(PUZZLE_HORIZON), "fleet_unprotected": Family(FLEET_HORIZON, qualified=False)}
SHARDS = {"double_pendulum": 64, "battleship": 32, "sudoku": 64, "fleet_unprotected": 8}
FACTORIES = {"double_pendulum": DoublePendulum, "battleship": Battleship, "sudoku": Sudoku, "fleet_unprotected": Battleship}
WITNESSES = {"double_pendulum": BalanceWitness, "battleship": FleetWitness, "sudoku": PuzzleWitness}
SOURCES = (
    ".github/workflows/wide-transfer-relative-feedback-panel.yml",
    "WIDE_TRANSFER_RELATIVE_FEEDBACK_PANEL.md",
    "wide_transfer/relative-feedback-native-requirements.txt",
    "wide_transfer/relative_feedback_battleship.py",
    "wide_transfer/relative_feedback_double_pendulum.py",
    "wide_transfer/relative_feedback_native_panel.py",
    "wide_transfer/relative_feedback_sudoku.py",
    "wide_transfer/relative_feedback_witness.py",
)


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
        witness = WITNESSES[family]
        nominal = witness(environment.task, regime) if family != "sudoku" else None
        values = []
        for _ in range(count):
            world.reset()
            policy = nominal if nominal is not None else witness(environment.task, regime)
            for _ in range(world.interface.horizon - 1):
                _, outcome = world.step(policy.action())
                if outcome.done:
                    break
            if not outcome.done:
                _, outcome = world.step(world.interface.fallback)
            if not outcome.done or environment.blocked:
                raise ValueError("the independent native witness did not complete within the registered interface")
            values.append(outcome.reward)
        return values
    finally:
        environment.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    if family == "double_pendulum":
        height_penalty = (2 - 1.2)**2
        upper = floor + (1 - floor) * (1 - height_penalty / 10)
    elif (family, regime) == ("battleship", "objective"):
        upper = complete_fleet_upper(floor)
    else:
        upper = 1.0
    feasible = mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS))
    return min(feasible, upper), upper


PANEL = FeedbackSwitchEvaluation("external-relative-feedback", FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def lock():
    learner = verify()
    path = ROOT / "wide_transfer" / "relative-feedback-panel-lock.json"
    expected = dict(learner=learner, sources={item: file_hash(ROOT / item) for item in SOURCES})
    if read_json(path) != expected:
        raise ValueError("a relative feedback task registration source is missing or has changed")
    return file_hash(path)

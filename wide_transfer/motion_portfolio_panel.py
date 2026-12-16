"""Register simultaneous delivery, finite-resource bids, and orbital capture."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.motion_portfolio_evaluation import MotionPortfolioEvaluation
from wide_transfer.motion_portfolio_rendezvous import DROPOUT, HORIZON as ORBIT_HORIZON, Rendezvous, RendezvousWitness
from wide_transfer.motion_portfolio_warehouse import HORIZON as WAREHOUSE_HORIZON, Warehouse, WarehouseWitness
from wide_transfer.motion_portfolio_zumo import HORIZON as ZUMO_HORIZON, Zumo, ZumoWitness, oracle
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_motion_portfolio import verify


FAMILIES = {
    "robot_warehouse": Family(WAREHOUSE_HORIZON),
    "oshi_zumo": Family(ZUMO_HORIZON),
    "orbital_rendezvous": Family(ORBIT_HORIZON),
    "zumo_unprotected": Family(ZUMO_HORIZON, qualified=False),
}
SHARDS = {"robot_warehouse": 64, "oshi_zumo": 32, "orbital_rendezvous": 64, "zumo_unprotected": 8}
FACTORIES = {"robot_warehouse": Warehouse, "oshi_zumo": Zumo, "orbital_rendezvous": Rendezvous,
             "zumo_unprotected": Zumo}
WITNESSES = {"robot_warehouse": WarehouseWitness, "oshi_zumo": ZumoWitness, "orbital_rendezvous": RendezvousWitness}
SOURCES = (
    ".github/workflows/wide-transfer-motion-portfolio-panel.yml",
    "WIDE_TRANSFER_MOTION_PORTFOLIO_PANEL.md",
    "wide_transfer/motion_portfolio_panel.py",
    "wide_transfer/motion_portfolio_rendezvous.py",
    "wide_transfer/motion_portfolio_report.py",
    "wide_transfer/motion_portfolio_warehouse.py",
    "wide_transfer/motion_portfolio_zumo.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
)
MANIFEST = ROOT / "wide_transfer" / "motion-portfolio-panel-lock.json"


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
            raise ValueError("the native catalogue overlaps the retreat command")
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
            if not outcome.done or native.blocked:
                raise ValueError("the witness left the registered interaction or command envelope")
            scores.append(outcome.reward)
        return scores
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    if family == "oshi_zumo":
        value = oracle(regime, floor)
        return value, value
    upper = 1 - DROPOUT * (1 - floor) if family == "orbital_rendezvous" and regime == "dynamics" else 1.
    feasible = mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS))
    return min(feasible, upper), upper


PANEL = MotionPortfolioEvaluation("external-motion-portfolio", FAMILIES, NativeEpisodes, regimes,
                                  oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("a motion portfolio task registration source is missing or has changed")
    return file_hash(MANIFEST)

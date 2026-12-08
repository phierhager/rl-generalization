"""Register stochastic banking, shared graph construction, and hybrid dispatch."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.completion_portfolio_microgrid import DROPOUT, HORIZON as GRID_HORIZON, DispatchWitness, Microgrid
from wide_transfer.completion_portfolio_mmst import HORIZON as GRAPH_HORIZON, GraphConstruction, GraphWitness
from wide_transfer.completion_portfolio_pig import HORIZON as PIG_HORIZON, Pig, PigWitness, oracle
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_completion_portfolio import verify


FAMILIES = {
    "open_spiel_pig": Family(PIG_HORIZON),
    "multi_spanning_tree": Family(GRAPH_HORIZON),
    "microgrid_dispatch": Family(GRID_HORIZON),
    "pig_unprotected": Family(PIG_HORIZON, qualified=False),
}
SHARDS = {"open_spiel_pig": 32, "multi_spanning_tree": 64, "microgrid_dispatch": 64, "pig_unprotected": 8}
FACTORIES = {"open_spiel_pig": Pig, "multi_spanning_tree": GraphConstruction,
             "microgrid_dispatch": Microgrid, "pig_unprotected": Pig}
WITNESSES = {"open_spiel_pig": PigWitness, "multi_spanning_tree": GraphWitness, "microgrid_dispatch": DispatchWitness}
SOURCES = (
    ".github/workflows/wide-transfer-completion-portfolio-panel.yml",
    "WIDE_TRANSFER_COMPLETION_PORTFOLIO_PANEL.md",
    "wide_transfer/completion_portfolio_panel.py",
    "wide_transfer/completion_portfolio_pig.py",
    "wide_transfer/completion_portfolio_mmst.py",
    "wide_transfer/completion_portfolio_microgrid.py",
    "wide_transfer/completion_portfolio_report.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
)
MANIFEST = ROOT / "wide_transfer" / "completion-portfolio-panel-lock.json"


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
                raise ValueError("the witness left the registered interaction or action limits")
            scores.append(outcome.reward)
        return scores
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    if family == "open_spiel_pig":
        score = oracle(regime, floor)
        return score, score
    upper = 1 - DROPOUT * (1 - floor) if family == "microgrid_dispatch" and regime == "dynamics" else 1.
    feasible = mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS))
    return min(feasible, upper), upper


PANEL = CompletionPortfolioEvaluation("external-completion-portfolio", FAMILIES, NativeEpisodes, regimes,
                                      oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("a completion portfolio task registration source is missing or changed")
    return file_hash(MANIFEST)

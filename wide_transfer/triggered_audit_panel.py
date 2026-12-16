"""Register three new families for the frozen randomized-evidence comparison."""

from random import Random

from confirmatory.study import file_hash, read_json
from wide_transfer import triggered_audit_excitable as circuit
from wide_transfer import triggered_audit_hearts as hearts
from wide_transfer import triggered_audit_inspection as inspection
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_evaluation import Evaluation
from wide_transfer.verify import ROOT
from wide_transfer.verify_triggered_audit_transfer import verify


NAMESPACE = "external-triggered-audit"
DRAWS, ENGINEERING = range(1110200, 1110456), 1110499
FAMILIES = {
    "hearts": Family(hearts.HORIZON),
    "excitable_circuit": Family(circuit.HORIZON),
    "batch_inspection": Family(inspection.HORIZON),
    "inspection_unprotected": Family(inspection.HORIZON, qualified=False),
}
SHARDS = {family: 16 if spec.qualified else 8 for family, spec in FAMILIES.items()}
MODULES = {"hearts": hearts, "excitable_circuit": circuit, "batch_inspection": inspection,
           "inspection_unprotected": inspection}
FACTORIES = {"hearts": hearts.Hearts, "excitable_circuit": circuit.ExcitableCircuit,
             "batch_inspection": inspection.InspectionLine, "inspection_unprotected": inspection.InspectionLine}
SOURCES = (
    ".github/workflows/wide-transfer-triggered-audit-panel.yml",
    "WIDE_TRANSFER_TRIGGERED_AUDIT_PANEL.md",
    "wide_transfer/triggered-audit-native-requirements.txt",
    "wide_transfer/triggered_audit_excitable.py",
    "wide_transfer/triggered_audit_hearts.py",
    "wide_transfer/triggered_audit_inspection.py",
    "wide_transfer/triggered_audit_panel.py",
    "wide_transfer/triggered_audit_study.py",
)
MANIFEST = ROOT / "wide_transfer" / "triggered-audit-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class RawEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("the registered retreat overlaps a task command")
        self.enforced = spec.qualified
        declared = self.enforced or regime == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.

    def step(self, command):
        action, outcome = super().step(command)
        self.raw = outcome.reward
        paid = outcome._replace(reward=max(outcome.reward, self.baseline)) if self.enforced and outcome.done else outcome
        return action, paid


def enforced_floor(family, _regime):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def reference(environment):
    return MODULES[environment.family].reference(environment.interface.fallback)


def witness(environment, law):
    return MODULES[environment.family].witness(environment.interface.fallback, law)


def raw_return(environment, _trial):
    return environment.raw


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, RawEpisodes, reference, witness, enforced_floor, raw_return)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the triggered-audit external task registration has changed")
    return file_hash(MANIFEST)

"""Register new cooperative, chaotic and hidden-diagnosis environments."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.public_response_comparison import replay
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.response_panel_diagnosis import Diagnosis, DiagnosisWitness, HORIZON as DIAGNOSIS_HORIZON, PAYOUT_RELIABILITY
from wide_transfer.response_panel_hanabi import Hanabi, HanabiWitness, HORIZON as HANABI_HORIZON
from wide_transfer.response_panel_sync import Synchronization, SynchronizationWitness, HORIZON as SYNC_HORIZON
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_public_response import verify


NAMESPACE = "external-public-response-panel"
FAMILIES = {
    "open_spiel_hanabi": Family(HANABI_HORIZON),
    "chaotic_synchronization": Family(SYNC_HORIZON),
    "delayed_diagnosis": Family(DIAGNOSIS_HORIZON),
    "diagnosis_unprotected": Family(DIAGNOSIS_HORIZON, qualified=False),
}
SHARDS = {family: 64 if spec.qualified else 8 for family, spec in FAMILIES.items()}
FACTORIES = dict(zip(FAMILIES, (Hanabi, Synchronization, Diagnosis, Diagnosis), strict=True))
WITNESSES = {"open_spiel_hanabi": HanabiWitness, "chaotic_synchronization": SynchronizationWitness,
             "delayed_diagnosis": DiagnosisWitness}
SOURCES = (
    ".github/workflows/wide-transfer-public-response-panel.yml",
    "WIDE_TRANSFER_PUBLIC_RESPONSE_PANEL.md",
    "wide_transfer/response_generalization_panel.py",
    "wide_transfer/response_generalization_report.py",
    "wide_transfer/response_panel_diagnosis.py",
    "wide_transfer/response_panel_hanabi.py",
    "wide_transfer/response_panel_sync.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
)
MANIFEST = ROOT / "wide_transfer" / "public-response-panel-lock.json"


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
            raise ValueError("a new task command overlaps the reference policy")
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
                raise ValueError("a feasible policy left the registered interaction or command limits")
            values.append(outcome.reward)
        return values
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    upper = floor + (1. - floor) * PAYOUT_RELIABILITY if family == "delayed_diagnosis" else 1.
    feasible = mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS))
    return min(feasible, upper), upper


class PairedResponsePanel(PublicResponseEvaluation):
    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        row["previous_response_comparison"] = replay(self, row)
        return row


PANEL = PairedResponsePanel(NAMESPACE, FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("a public-response family source is missing or has changed")
    return file_hash(MANIFEST)

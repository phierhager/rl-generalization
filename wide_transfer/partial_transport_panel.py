"""Register held-out Oware, bistable switching and delayed quantum state preparation."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer import partial_transport_oware as oware
from wide_transfer import partial_transport_qubit as quantum
from wide_transfer import partial_transport_snap as actuator
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.partial_transport_evaluation import PartialTransportEvaluation
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_partial_transport import verify


NAMESPACE = "external-partial-response"
DRAWS, ENGINEERING = range(1103600, 1103856), 1103999
FAMILIES = {
    "oware": Family(oware.HORIZON),
    "bistable_actuator": Family(actuator.HORIZON),
    "qubit_preparation": Family(quantum.HORIZON),
    "oware_unprotected": Family(oware.HORIZON, qualified=False),
}
SHARDS = {name: 32 if spec.qualified else 8 for name, spec in FAMILIES.items()}
FACTORIES = {"oware": oware.Oware, "bistable_actuator": actuator.BistableActuator,
             "qubit_preparation": quantum.QubitPreparation, "oware_unprotected": oware.Oware}
WITNESSES = {"oware": oware.OwareWitness, "bistable_actuator": actuator.BistableWitness,
             "qubit_preparation": quantum.QubitWitness}
SOURCES = (
    ".github/workflows/wide-transfer-partial-transport-panel.yml",
    "WIDE_TRANSFER_PARTIAL_TRANSPORT_PANEL.md",
    "wide_transfer/checked-progress-native-requirements.txt",
    "wide_transfer/partial_transport_oware.py",
    "wide_transfer/partial_transport_panel.py",
    "wide_transfer/partial_transport_qubit.py",
    "wide_transfer/partial_transport_snap.py",
    "wide_transfer/partial_transport_study.py",
)
MANIFEST = ROOT / "wide_transfer" / "partial-transport-panel-lock.json"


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
            raise ValueError("a task command overlaps the emergency retreat")
        self.enforced = spec.qualified
        declared = self.enforced or regime == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

    def step(self, command):
        action, outcome = super().step(command)
        if self.enforced and outcome.done:
            outcome = outcome._replace(reward=max(self.baseline, outcome.reward))
        return action, outcome


def feasible_values(family, regime, seed, count):
    environment = NativeEpisodes(family, regime, 0, seed)
    world = CheckedTrials(environment)
    values = []
    try:
        for _ in range(count):
            world.reset()
            policy = WITNESSES[family](environment.task, regime)
            outcome = None
            for _ in range(world.interface.horizon - 1):
                _, outcome = world.step(policy.action())
                if outcome.done:
                    break
            if outcome is None or not outcome.done:
                _, outcome = world.step(world.interface.fallback)
                world.truncate()
            values.append(outcome.reward)
        if environment.blocked:
            raise ValueError("a feasible public witness used an unavailable command")
    finally:
        environment.close()
    return values


def oracle_bracket(family, regime, seed):
    return mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS)), 1.


PANEL = PartialTransportEvaluation(NAMESPACE, FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the partial response task registration has changed")
    return file_hash(MANIFEST)

"""Register bargaining, cache admission and distributed field control."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.transport_panel_bargaining import HORIZON as BARGAINING_HORIZON, Bargaining, BargainingWitness
from wide_transfer.transport_panel_cache import HORIZON as CACHE_HORIZON, Cache, CacheWitness, clairvoyant_returns
from wide_transfer.transport_panel_field import HORIZON as FIELD_HORIZON, Field, FieldWitness
from wide_transfer.transport_response_comparison import replay
from wide_transfer.transport_response_evaluation import TransportResponseEvaluation
from wide_transfer.verify import ROOT
from wide_transfer.verify_transport_response import verify


NAMESPACE = "external-transport-response-panel"
FAMILIES = {
    "open_spiel_bargaining": Family(BARGAINING_HORIZON),
    "hidden_workload_cache": Family(CACHE_HORIZON),
    "reaction_diffusion_field": Family(FIELD_HORIZON),
    "bargaining_unprotected": Family(BARGAINING_HORIZON, qualified=False),
}
SHARDS = {family: 64 if spec.qualified else 8 for family, spec in FAMILIES.items()}
FACTORIES = {"open_spiel_bargaining": Bargaining, "hidden_workload_cache": Cache,
             "reaction_diffusion_field": Field, "bargaining_unprotected": Bargaining}
WITNESSES = {"open_spiel_bargaining": BargainingWitness, "hidden_workload_cache": CacheWitness,
             "reaction_diffusion_field": FieldWitness}
SOURCES = (
    ".github/workflows/wide-transfer-transport-response-panel.yml",
    "WIDE_TRANSFER_TRANSPORT_RESPONSE_PANEL.md",
    "wide_transfer/transport_response_panel.py",
    "wide_transfer/transport_response_report.py",
    "wide_transfer/transport_panel_bargaining.py",
    "wide_transfer/transport_panel_cache.py",
    "wide_transfer/transport_panel_field.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
)
MANIFEST = ROOT / "wide_transfer" / "transport-response-panel-lock.json"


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
            raise ValueError("a task command overlaps the registered reference")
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
                raise ValueError("the witness left the registered command and episode limits")
            values.append(outcome.reward)
        return values
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    values = feasible_values(family, regime, seed, ASSESSMENT_RESETS)
    if family != "hidden_workload_cache":
        return mean(values), 1.
    ceiling = clairvoyant_returns(seed, regime, FAMILIES[family].baseline, ASSESSMENT_RESETS)
    if any(value > upper + 1e-12 for value, upper in zip(values, ceiling, strict=True)):
        raise ValueError("the cache witness exceeded its matched clairvoyant optimum")
    return mean(values), mean(ceiling)


class PairedTransportPanel(TransportResponseEvaluation):
    def case(self, family, regime, draw):
        row = super().case(family, regime, draw)
        row["previous_response_comparison"] = replay(self, row)
        return row


PANEL = PairedTransportPanel(NAMESPACE, FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("a registered response-transport source is missing or has changed")
    return file_hash(MANIFEST)

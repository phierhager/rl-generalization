"""Bind the frozen hazard screen to three new environment families."""

from random import Random

from confirmatory.study import file_hash, read_json
from wide_transfer import hazard_screen_backgammon as backgammon
from wide_transfer import hazard_screen_procurement as procurement
from wide_transfer import hazard_screen_traffic as traffic
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.hazard_screen_evaluation import Evaluation
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_hazard_screen_transfer import verify


NAMESPACE = "external-hazard-screen"
DRAWS, ENGINEERING = range(1111200, 1111456), 1111499
FAMILIES = {
    "hyper_backgammon": Family(backgammon.HORIZON),
    "traffic_metering": Family(traffic.HORIZON),
    "sealed_procurement": Family(procurement.HORIZON),
    "procurement_unprotected": Family(procurement.HORIZON, qualified=False),
}
SHARDS = dict(hyper_backgammon=32, traffic_metering=16, sealed_procurement=16, procurement_unprotected=8)
MODULES = dict(hyper_backgammon=backgammon, traffic_metering=traffic, sealed_procurement=procurement,
               procurement_unprotected=procurement)
FACTORIES = dict(hyper_backgammon=backgammon.Backgammon, traffic_metering=traffic.Metering,
                 sealed_procurement=procurement.Procurement, procurement_unprotected=procurement.Procurement)
SOURCES = (
    ".github/workflows/wide-transfer-hazard-screen-panel.yml",
    "WIDE_TRANSFER_HAZARD_SCREEN_PANEL.md",
    "wide_transfer/hazard-screen-native-requirements.txt",
    "wide_transfer/hazard_screen_backgammon.py",
    "wide_transfer/hazard_screen_panel.py",
    "wide_transfer/hazard_screen_procurement.py",
    "wide_transfer/hazard_screen_traffic.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "hazard-screen-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("the registered retreat overlaps a native command")
        self.enforced = spec.qualified
        declared = self.enforced or regime == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.


def enforced_floor(family, _regime):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


def reference(world):
    return MODULES[world.family].reference(world.interface.fallback)


def witness(world, law):
    return MODULES[world.family].witness(world.interface.fallback, law)


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, NativeEpisodes, reference, witness, enforced_floor, raw_return)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the registered hazard-screen task sources or learner have changed")
    return file_hash(MANIFEST)

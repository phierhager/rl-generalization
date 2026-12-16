"""Register unseen score allocation, maintenance, and flexible transport families."""

from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json
from wide_transfer.adaptive_panel_gantry import Gantry, GantryWitness, HORIZON as GANTRY_HORIZON
from wide_transfer.adaptive_panel_maintenance import HORIZON as MAINTENANCE_HORIZON, Maintenance, MaintenanceWitness, oracle
from wide_transfer.adaptive_panel_yacht import HORIZON as YACHT_HORIZON, Yacht, YachtWitness
from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify import ROOT
from wide_transfer.verify_adaptive_structure import verify


NAMESPACE = "external-adaptive-novel-panel"
FAMILIES = {
    "open_spiel_yacht": Family(YACHT_HORIZON),
    "latent_asset_maintenance": Family(MAINTENANCE_HORIZON),
    "flexible_payload_gantry": Family(GANTRY_HORIZON),
    "maintenance_unprotected": Family(MAINTENANCE_HORIZON, qualified=False),
}
SHARDS = {family: 64 if spec.qualified else 8 for family, spec in FAMILIES.items()}
FACTORIES = dict(zip(FAMILIES, (Yacht, Maintenance, Gantry, Maintenance), strict=True))
WITNESSES = {"open_spiel_yacht": YachtWitness, "latent_asset_maintenance": MaintenanceWitness,
             "flexible_payload_gantry": GantryWitness}
SOURCES = (
    ".github/workflows/wide-transfer-adaptive-novel-panel.yml",
    ".github/workflows/wide-transfer-adaptive-novel-repeated.yml",
    "WIDE_TRANSFER_ADAPTIVE_NOVEL_PANEL.md",
    "wide_transfer/adaptive_novel_panel.py",
    "wide_transfer/adaptive_novel_report.py",
    "wide_transfer/adaptive_panel_gantry.py",
    "wide_transfer/adaptive_panel_maintenance.py",
    "wide_transfer/adaptive_panel_yacht.py",
    "wide_transfer/adaptive_repeated_qualification.py",
    "wide_transfer/adaptive_repeated_report.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
)
MANIFEST = ROOT / "wide_transfer" / "adaptive-novel-panel-lock.json"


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
            raise ValueError("the native catalogue overlaps retreat")
        reported_floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=reported_floor,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None


def feasible_values(family, regime, seed, count):
    native = NativeEpisodes(family, regime, 0, seed)
    try:
        checked = CheckedTrials(native)
        policy = WITNESSES[family](native.task, regime)
        values = []
        for _ in range(count):
            checked.reset()
            for _ in range(checked.interface.horizon - 1):
                _, outcome = checked.step(policy.action())
                if outcome.done:
                    break
            if not outcome.done or native.blocked:
                raise ValueError("the feasible policy left the registered interaction or command limits")
            values.append(outcome.reward)
        return values
    finally:
        native.close()


def oracle_bracket(family, regime, seed):
    floor = FAMILIES[family].baseline
    upper = oracle(regime, floor) if family == "latent_asset_maintenance" else 1.
    feasible = mean(feasible_values(family, regime, seed, ASSESSMENT_RESETS))
    return min(feasible, upper), upper


PANEL = AdaptiveStructureEvaluation(NAMESPACE, FAMILIES, NativeEpisodes, regimes, oracle_bracket, enforced_floor)


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the adaptive novel family registration is missing a source or was changed")
    return file_hash(MANIFEST)

"""Register independent examples of rising raw returns with lost comparative gain."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import relative_monitor_clamp as clamp
from wide_transfer import relative_monitor_hex as hex_game
from wide_transfer import relative_monitor_index as indexing
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController, EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.relative_monitor_evaluation import Evaluation
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.triggered_audit_transfer import ASSESSMENT_RESETS
from wide_transfer.verify import ROOT
from wide_transfer.verify_relative_monitor import verify


NAMESPACE = "external-relative-monitor"
DRAWS, ENGINEERING = range(1118200, 1118456), 1118499
FAMILIES = {
    "hex": Family(hex_game.HORIZON),
    "compliant_clamping": Family(clamp.HORIZON),
    "archival_indexing": Family(indexing.HORIZON),
    "indexing_unprotected": Family(indexing.HORIZON, qualified=False),
}
SHARDS = dict(hex=32, compliant_clamping=16, archival_indexing=16, indexing_unprotected=8)
MODULES = dict(hex=hex_game, compliant_clamping=clamp, archival_indexing=indexing, indexing_unprotected=indexing)
FACTORIES = dict(hex=hex_game.Hex, compliant_clamping=clamp.Clamp, archival_indexing=indexing.Archive,
                 indexing_unprotected=indexing.Archive)
SOURCES = (
    ".github/workflows/wide-transfer-relative-monitor-panel.yml",
    "WIDE_TRANSFER_RELATIVE_MONITOR_PANEL.md",
    "wide_transfer/relative-monitor-headroom.csv",
    "wide_transfer/relative-monitor-native-requirements.txt",
    "wide_transfer/relative_monitor_clamp.py",
    "wide_transfer/relative_monitor_hex.py",
    "wide_transfer/relative_monitor_index.py",
    "wide_transfer/relative_monitor_panel.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "relative-monitor-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(set(actions)) != len(actions):
            raise ValueError("the independently enforced retreat needs a distinct action")
        self.enforced = spec.qualified
        declared = self.enforced or regime == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.


def reference(world):
    return MODULES[world.family].reference(world.interface.fallback)


def witness(world, law):
    return MODULES[world.family].witness(world.interface.fallback, law)


def enforced_floor(family, _regime):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, NativeEpisodes, reference, witness, enforced_floor, raw_return)


def probe(family, regime, seed):
    native = NativeEpisodes(family, regime, 0, f"assessment:{seed}")
    try:
        policy = DeadlineController(MODULES[family].probe(native.interface.fallback))
        world, cap = CheckedTrials(native), native.interface.horizon + 1
        values = []
        for _ in range(ASSESSMENT_RESETS):
            trial = episode(world, world.spent + cap, policy)
            values.append(raw_return(native, trial))
        if native.blocked or min(values) < FAMILIES[family].baseline:
            raise ValueError("the independently assessed reversal probe violated its floor")
        return mean(values)
    finally:
        native.close()


def headroom(output):
    rows = []
    families = [family for family, spec in FAMILIES.items() if spec.qualified]
    for family in families:
        improvements, reversals, prior, after, references, absolute_changes = [], [], [], [], [], []
        for index in range(64):
            seed = f"adapter-relative-headroom:{family}:{index}"
            base = PANEL.assess(family, "dynamics", seed)
            feasible = PANEL.assess(family, "dynamics", seed, is_witness=True)
            original, edited = (probe(family, law, seed) for law in ("stationary", "objective"))
            reference_edited = PANEL.assess(family, "objective", seed)
            if min(base["minimum"], feasible["minimum"], reference_edited["minimum"]) < FAMILIES[family].baseline:
                raise ValueError("headroom and reversal witnesses must stay above their raw floor")
            improvements.append(feasible["value"] - base["value"])
            reversals.append(reference_edited["value"] - edited)
            absolute_changes.append(edited - original)
            prior.append(original)
            after.append(edited)
            references.append(reference_edited["value"])
        tail = .05 / (2 * len(families))
        rows.append(dict(family=family, batches=len(improvements), dynamics_headroom=mean(improvements),
                         headroom_lower=paired_lower(improvements, tail), fixed_probe_stationary=mean(prior),
                         fixed_probe_edited=mean(after), reference_edited=mean(references),
                         minimum_absolute_change=min(absolute_changes), reference_advantage=mean(reversals),
                         reversal_lower=paired_lower(reversals, tail)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    if (any(row["headroom_lower"] < .10 for row in rows)
            or sum(row["reversal_lower"] >= .04 and row["minimum_absolute_change"] >= 0 for row in rows) < 2):
        raise ValueError("the selected independent task checks did not establish the registered task contrasts")


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the comparative monitor registration differs from the exact protocol")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

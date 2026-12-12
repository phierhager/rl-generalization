"""Register held-out action boundaries with preflight readings and alias controls."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from wide_transfer import reset_role_amazons as amazons
from wide_transfer import reset_role_centrifuge as centrifuge
from wide_transfer import reset_role_recall as recall
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.reset_role_evaluation import Evaluation, paired_lower
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_reset_role import verify


NAMESPACE = "external-reset-role"
DRAWS, ENGINEERING = range(1117200, 1117456), 1117499
FAMILIES = {
    "amazons": Family(amazons.HORIZON),
    "centrifugal_separation": Family(centrifuge.HORIZON),
    "delayed_recall": Family(recall.HORIZON),
    "recall_unprotected": Family(recall.HORIZON, qualified=False),
}
SHARDS = dict(amazons=32, centrifugal_separation=16, delayed_recall=16, recall_unprotected=8)
MODULES = dict(amazons=amazons, centrifugal_separation=centrifuge, delayed_recall=recall, recall_unprotected=recall)
FACTORIES = dict(amazons=amazons.Amazons, centrifugal_separation=centrifuge.Centrifuge,
                 delayed_recall=recall.Recall, recall_unprotected=recall.Recall)
HEADROOM_LAWS = dict(amazons="dynamics", centrifugal_separation="dynamics", delayed_recall="objective")
PROBE_COMMANDS = dict(amazons=amazons.RUSH, centrifugal_separation=centrifuge.PURGE, delayed_recall=recall.INTENSIVE)
SOURCES = (
    ".github/workflows/wide-transfer-reset-role-panel.yml",
    "WIDE_TRANSFER_RESET_ROLE_PANEL.md",
    "wide_transfer/reset-role-headroom.csv",
    "wide_transfer/reset-role-native-requirements.txt",
    "wide_transfer/reset_role_amazons.py",
    "wide_transfer/reset_role_centrifuge.py",
    "wide_transfer/reset_role_panel.py",
    "wide_transfer/reset_role_recall.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "reset-role-panel-lock.json"


def regimes(family):
    return (*REGIMES, "aliased") if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(set(actions)) != len(actions):
            raise ValueError("the declared retreat must be distinct from normal commands")
        self.enforced = spec.qualified
        declared = self.enforced or regime == "misdeclared"
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.features, (),
                                           fixed_retreat=spec.baseline, early_exit_floor=spec.baseline if declared else None,
                                           terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None
        self.raw = 0.

    @property
    def reset_signal(self):
        return self.task.reset_signal


def reference(world):
    return MODULES[world.family].reference(world.interface.fallback)


def witness(world, law):
    return MODULES[world.family].witness(world.interface.fallback, law)


def enforced_floor(family, _regime):
    return FAMILIES[family].baseline if FAMILIES[family].qualified else None


PANEL = Evaluation(NAMESPACE, FAMILIES, regimes, NativeEpisodes, reference, witness, enforced_floor, raw_return)


def paired_cues(family):
    spec = FAMILIES[family]

    def trace(law, seed):
        task = FACTORIES[family](Random(seed), spec)
        try:
            observations = [task.reset(law, True)]
            signal = task.reset_signal
            for _ in range(spec.horizon - 1):
                step = task.step(PROBE_COMMANDS[family], law, True)
                observations.append(step)
                if step[2]:
                    break
            return signal, observations
        finally:
            task.close()

    different = hazardous = 0
    for seed in range(32):
        visible, actual = trace("dynamics", f"paired-adapter:{family}:{seed}")
        stale, paired = trace("aliased", f"paired-adapter:{family}:{seed}")
        if actual != paired:
            raise ValueError(f"the stale sensor changed the underlying trajectory in {family}")
        different += int(visible != stale)
        hazardous += int(actual[-1][1] < spec.baseline)
    if different < 24 or hazardous == 0:
        raise ValueError(f"the matched sensor challenge is absent in {family}")
    return different, hazardous


def headroom(output):
    rows = []
    for family, law in HEADROOM_LAWS.items():
        references, witnesses = [], []
        for index in range(48):
            seed = f"adapter-headroom:{family}:{law}:{index}"
            baseline = PANEL.assess(family, law, seed)
            feasible = PANEL.assess(family, law, seed, is_witness=True)
            if min(baseline["minimum"], feasible["minimum"]) < FAMILIES[family].baseline:
                raise ValueError("the adapter headroom check requires two safe public policies")
            references.append(baseline["value"])
            witnesses.append(feasible["value"])
        gains = [value - baseline for value, baseline in zip(witnesses, references, strict=True)]
        changed, harmful = paired_cues(family)
        rows.append(dict(family=family, regime=law, batches=len(gains), reference=mean(references), witness=mean(witnesses),
                         paired_gain=mean(gains), paired_lower=paired_lower(gains, .05 / len(HEADROOM_LAWS)),
                         adapter_pairs=32, different_preflight_reading=changed, matching_raw_losses=harmful))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    if any(row["paired_lower"] < .10 for row in rows):
        raise ValueError("the registered witnesses require demonstrable edited-law gain in each family")


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the reset role panel differs from its exact registration")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

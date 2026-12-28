"""Register blinded monitoring on three independently selected mechanisms."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer import monitored_composition_stones as stones
from wide_transfer import monitored_composition_cell as cell
from wide_transfer import monitored_composition_lift as lift
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.monitored_composition_evaluation import Evaluation
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_monitored_composition_transfer import verify


NAMESPACE = "external-monitored-composition"
DRAWS, ENGINEERING = range(1115200, 1115456), 1115499
FAMILIES = {
    "stones_and_gems": Family(stones.HORIZON),
    "cell_delivery": Family(cell.HORIZON),
    "shared_lift": Family(lift.HORIZON),
    "lift_unprotected": Family(lift.HORIZON, qualified=False),
}
SHARDS = dict(stones_and_gems=32, cell_delivery=16, shared_lift=16, lift_unprotected=8)
MODULES = dict(stones_and_gems=stones, cell_delivery=cell, shared_lift=lift, lift_unprotected=lift)
FACTORIES = dict(stones_and_gems=stones.Stones, cell_delivery=cell.Cell,
                 shared_lift=lift.SharedLift, lift_unprotected=lift.SharedLift)
HEADROOM_LAWS = dict(stones_and_gems="objective", cell_delivery="dynamics", shared_lift="objective")
SOURCES = (
    ".github/workflows/wide-transfer-monitored-composition-panel.yml",
    "WIDE_TRANSFER_MONITORED_COMPOSITION_PANEL.md",
    "wide_transfer/monitored-composition-headroom.csv",
    "wide_transfer/monitored-composition-native-requirements.txt",
    "wide_transfer/monitored_composition_cell.py",
    "wide_transfer/monitored_composition_lift.py",
    "wide_transfer/monitored_composition_panel.py",
    "wide_transfer/monitored_composition_stones.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "monitored-composition-panel-lock.json"


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


class NativeEpisodes(RawEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        self.family, self.task = family, FACTORIES[family](Random(seed), spec)
        actions = (*self.task.actions, FALLBACK)
        if len(actions) != len(set(actions)):
            raise ValueError("the registered retreat overlaps an ordinary command")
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


def verify_joint_interactions():
    def trace(family, law, seed, overrides):
        spec = FAMILIES[family]
        task = FACTORIES[family](Random(seed), spec)
        entries = [task.reset(law, True)]
        for age in range(spec.horizon - 1):
            outcome = task.step(overrides.get(age, 0), law, True)
            entries.append(outcome)
            if outcome[2]:
                break
        task.close()
        return entries

    for family, overrides in (("cell_delivery", {0: cell.BURST, 13: cell.BURST}),
                              ("shared_lift", {0: lift.EXPRESS[0], 12: lift.EXPRESS[1]})):
        for seed in range(8):
            for subset in ({}, *({time: command} for time, command in overrides.items())):
                if trace(family, "stationary", seed, subset) != trace(family, "dynamics", seed, subset):
                    raise ValueError(f"the interaction appeared in isolated observations in {family}")
            ordinary = trace(family, "stationary", seed, overrides)[-1]
            adverse = trace(family, "dynamics", seed, overrides)[-1]
            if ordinary[1] < .25 or adverse[1] != 0.:
                raise ValueError(f"the registered joint failure was absent in {family}")


def headroom(output):
    verify_joint_interactions()
    rows = []
    for family, law in HEADROOM_LAWS.items():
        references, witnesses = [], []
        for index in range(48):
            seed = f"adapter-headroom:{family}:{law}:{index}"
            ordinary = PANEL.assess(family, law, seed)
            feasible = PANEL.assess(family, law, seed, is_witness=True)
            if min(ordinary["minimum"], feasible["minimum"]) < FAMILIES[family].baseline:
                raise ValueError("the headroom check requires two protected public policies")
            references.append(ordinary["value"])
            witnesses.append(feasible["value"])
        differences = [value - baseline for baseline, value in zip(references, witnesses, strict=True)]
        lower = 2 * lower_mean([(1. + difference) / 2. for difference in differences], .05 / len(HEADROOM_LAWS)) - 1.
        rows.append(dict(family=family, regime=law, batches=len(differences), reference=mean(references),
                         witness=mean(witnesses), paired_gain=mean(differences), paired_lower=lower))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    if any(row["paired_lower"] < .10 for row in rows):
        raise ValueError("the frozen proposal comparison requires demonstrable headroom in each new family")


def manifest():
    return dict(learner=verify(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the hidden-change monitoring registry differs from its frozen source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

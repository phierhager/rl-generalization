"""Register stress-test recovery on three new external mechanisms."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer import composition_backoff_lines as lines
from wide_transfer import composition_backoff_optical as optical
from wide_transfer import composition_backoff_replica as replica
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.composition_backoff_evaluation import Evaluation
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_composition_backoff_transfer import verify


NAMESPACE = "external-composition-backoff"
DRAWS, ENGINEERING = range(1114200, 1114456), 1114499
FAMILIES = {
    "lines_of_action": Family(lines.HORIZON),
    "optical_alignment": Family(optical.HORIZON),
    "replica_restoration": Family(replica.HORIZON),
    "replica_unprotected": Family(replica.HORIZON, qualified=False),
}
SHARDS = dict(lines_of_action=32, optical_alignment=16, replica_restoration=16, replica_unprotected=8)
MODULES = dict(lines_of_action=lines, optical_alignment=optical, replica_restoration=replica, replica_unprotected=replica)
FACTORIES = dict(lines_of_action=lines.LinesOfAction, optical_alignment=optical.PhaseAlignment,
                 replica_restoration=replica.ReplicaRestoration, replica_unprotected=replica.ReplicaRestoration)
HEADROOM_LAWS = dict(lines_of_action="objective", optical_alignment="dynamics", replica_restoration="objective")
SOURCES = (
    ".github/workflows/wide-transfer-composition-backoff-panel.yml",
    "WIDE_TRANSFER_COMPOSITION_BACKOFF_PANEL.md",
    "wide_transfer/composition-backoff-headroom.csv",
    "wide_transfer/composition-backoff-native-requirements.txt",
    "wide_transfer/composition_backoff_lines.py",
    "wide_transfer/composition_backoff_optical.py",
    "wide_transfer/composition_backoff_panel.py",
    "wide_transfer/composition_backoff_replica.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "composition-backoff-panel-lock.json"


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

    for family, overrides in (("optical_alignment", {0: optical.RELOCK, 14: optical.RELOCK}),
                              ("replica_restoration", {0: replica.RAPID[0], 12: replica.RAPID[1]})):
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
        raise ValueError("the stress-triggered backoff registry differs from its frozen source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

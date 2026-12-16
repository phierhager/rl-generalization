"""Register qualitatively new tasks and independent reference-relative headroom."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer import observed_decision_clobber as clobber
from wide_transfer import observed_decision_curing as curing
from wide_transfer import observed_decision_quorum as quorum
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.observed_decision_evaluation import Evaluation
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_observed_decision_transfer import verify


NAMESPACE = "external-observed-decision"
DRAWS, ENGINEERING = range(1112200, 1112456), 1112499
FAMILIES = {
    "clobber": Family(clobber.HORIZON),
    "thermal_curing": Family(curing.HORIZON),
    "delayed_quorum": Family(quorum.HORIZON),
    "quorum_unprotected": Family(quorum.HORIZON, qualified=False),
}
SHARDS = dict(clobber=32, thermal_curing=16, delayed_quorum=16, quorum_unprotected=8)
MODULES = dict(clobber=clobber, thermal_curing=curing, delayed_quorum=quorum, quorum_unprotected=quorum)
FACTORIES = dict(clobber=clobber.Clobber, thermal_curing=curing.Curing, delayed_quorum=quorum.Quorum,
                 quorum_unprotected=quorum.Quorum)
HEADROOM_LAWS = dict(clobber="objective", thermal_curing="dynamics", delayed_quorum="actions")
SOURCES = (
    ".github/workflows/wide-transfer-observed-decision-panel.yml",
    "WIDE_TRANSFER_OBSERVED_DECISION_PANEL.md",
    "wide_transfer/observed-decision-headroom.csv",
    "wide_transfer/observed-decision-native-requirements.txt",
    "wide_transfer/observed_decision_clobber.py",
    "wide_transfer/observed_decision_curing.py",
    "wide_transfer/observed_decision_panel.py",
    "wide_transfer/observed_decision_quorum.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "observed-decision-panel-lock.json"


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


def headroom(output):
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
        raise ValueError("the observed-decision registry differs from its frozen source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

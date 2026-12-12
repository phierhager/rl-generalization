"""Register external localized repair with joint failures after the third intervention."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer import localized_repair_pentago as pentago
from wide_transfer import localized_repair_finishing as finishing
from wide_transfer import localized_repair_renewable as stock
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.localized_repair_evaluation import Evaluation
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_localized_repair_transfer import verify


NAMESPACE = "external-localized-repair"
DRAWS, ENGINEERING = range(1116200, 1116456), 1116499
FAMILIES = {
    "pentago": Family(pentago.HORIZON),
    "material_finishing": Family(finishing.HORIZON),
    "renewable_stock": Family(stock.HORIZON),
    "stock_unprotected": Family(stock.HORIZON, qualified=False),
}
SHARDS = dict(pentago=32, material_finishing=16, renewable_stock=16, stock_unprotected=8)
MODULES = dict(pentago=pentago, material_finishing=finishing, renewable_stock=stock, stock_unprotected=stock)
FACTORIES = dict(pentago=pentago.Pentago, material_finishing=finishing.Finishing,
                 renewable_stock=stock.RenewableStock, stock_unprotected=stock.RenewableStock)
HEADROOM_LAWS = dict(pentago="objective", material_finishing="dynamics", renewable_stock="objective")
SOURCES = (
    ".github/workflows/wide-transfer-localized-repair-panel.yml",
    "WIDE_TRANSFER_LOCALIZED_REPAIR_PANEL.md",
    "wide_transfer/localized-repair-headroom.csv",
    "wide_transfer/localized-repair-native-requirements.txt",
    "wide_transfer/localized_repair_finishing.py",
    "wide_transfer/localized_repair_panel.py",
    "wide_transfer/localized_repair_pentago.py",
    "wide_transfer/localized_repair_renewable.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "localized-repair-panel-lock.json"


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

    for family, command, ages in (("material_finishing", finishing.RAPID, (0, 13, 27)),
                                  ("renewable_stock", stock.EXPEDITE, (0, 11, 23))):
        overrides = {time: command for time in ages}
        for seed in range(8):
            for omit in ages:
                subset = {time: action for time, action in overrides.items() if time != omit}
                if trace(family, "stationary", seed, subset) != trace(family, "dynamics", seed, subset):
                    raise ValueError(f"the changed interaction appeared before all the scheduled decisions in {family}")
            ordinary = trace(family, "stationary", seed, overrides)[-1]
            adverse = trace(family, "dynamics", seed, overrides)[-1]
            if ordinary[1] < .25 or adverse[1] != 0.:
                raise ValueError(f"the registered joint loss was absent in {family}")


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
        raise ValueError("the localized repair registry differs from its frozen source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

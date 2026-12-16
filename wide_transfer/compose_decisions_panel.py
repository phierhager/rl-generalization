"""Register external mechanisms for comparing single and composed feedback."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from wide_transfer import compose_decisions_breakthrough as pawn_race
from wide_transfer import compose_decisions_vacuum as vacuum
from wide_transfer import compose_decisions_assembly as assembly
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, Family
from wide_transfer.compose_decisions_evaluation import Evaluation
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.triggered_audit_panel import RawEpisodes, raw_return
from wide_transfer.verify import ROOT
from wide_transfer.verify_compose_decisions_transfer import verify


NAMESPACE = "external-compose-decisions"
DRAWS, ENGINEERING = range(1113200, 1113456), 1113499
FAMILIES = {
    "breakthrough": Family(pawn_race.HORIZON),
    "vacuum_pumping": Family(vacuum.HORIZON),
    "staged_assembly": Family(assembly.HORIZON),
    "assembly_unprotected": Family(assembly.HORIZON, qualified=False),
}
SHARDS = dict(breakthrough=32, vacuum_pumping=16, staged_assembly=16, assembly_unprotected=8)
MODULES = dict(breakthrough=pawn_race, vacuum_pumping=vacuum, staged_assembly=assembly, assembly_unprotected=assembly)
FACTORIES = dict(breakthrough=pawn_race.Breakthrough, vacuum_pumping=vacuum.Vacuum,
                 staged_assembly=assembly.Assembly, assembly_unprotected=assembly.Assembly)
HEADROOM_LAWS = dict(breakthrough="objective", vacuum_pumping="dynamics", staged_assembly="objective")
SOURCES = (
    ".github/workflows/wide-transfer-compose-decisions-panel.yml",
    "WIDE_TRANSFER_COMPOSE_DECISIONS_PANEL.md",
    "wide_transfer/compose-decisions-headroom.csv",
    "wide_transfer/compose-decisions-native-requirements.txt",
    "wide_transfer/compose_decisions_assembly.py",
    "wide_transfer/compose_decisions_breakthrough.py",
    "wide_transfer/compose_decisions_panel.py",
    "wide_transfer/compose_decisions_vacuum.py",
    "wide_transfer/triggered_audit_panel.py",
)
MANIFEST = ROOT / "wide_transfer" / "compose-decisions-panel-lock.json"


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


def verify_boost_interaction():
    def trace(law, seed, boosts):
        device = vacuum.Vacuum(Random(seed), FAMILIES["vacuum_pumping"])
        observed = [device.reset(law, True)]
        for age in range(device.limit):
            outcome = device.step(vacuum.BOOST if age in boosts else 1, law, True)
            observed.append(outcome)
            if outcome[2]:
                break
        return observed

    for seed in range(8):
        for boosts in ((), (0,), (12,), (25,)):
            if trace("stationary", seed, boosts) != trace("dynamics", seed, boosts):
                raise ValueError("the latent fatigue edit appeared in isolated probe outcomes")
        safe = trace("stationary", seed, (0, 12))[-1]
        adverse = trace("dynamics", seed, (0, 12))[-1]
        if safe[1] < .25 or adverse[1] != 0.:
            raise ValueError("the repeated-boost contrast did not activate the registered failure")


def headroom(output):
    verify_boost_interaction()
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
        raise ValueError("the composed-decision registry differs from its frozen source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headroom", type=Path, required=True)
    headroom(parser.parse_args().headroom)

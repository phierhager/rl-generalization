"""Test whether a checked model remains useful when another policy won the audit."""

import argparse
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.latent_observation_development import FAMILIES, known
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.spatial_fit import SpatialFit
from wide_transfer.stochastic_controller import restore
from wide_transfer.stochastic_renewal import paired_repair, recollect
from wide_transfer.structured_decisions import run
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(899500, 899512)
REGIMES = ("dynamics", "actions")
ARMS = ("incumbent_audit", "incumbent_effects", "archived_effects")
RECOVERY_BUDGET = 4096


def archive(family, seed):
    world = known(family, "stationary", f"learning:{seed}")
    try:
        fitted = run(world, f"learner:{seed}", BUDGET.initial, fit_factory=partial(SpatialFit, previous={}))
        if fitted["spent"] != BUDGET.initial or fitted["blocked"]:
            raise ValueError("a development run violated its interaction budget")
        initial = fitted["records"].get(fitted["initial"])
        available = [fitted["records"][cycle["bank"]["spatial"]] for cycle in fitted["cycles"]
                     if "spatial" in cycle.get("bank", {})]
        return initial, available[-1] if available else None
    finally:
        world.close()


def revise(world, seed, arm, selected, stored):
    horizon = world.interface.horizon
    floor = world.interface.fixed_retreat
    reference = Controller(Representation(), world.interface.fallback)
    previous = restore(selected, horizon) if selected else None
    basis = None
    if arm == "incumbent_effects" and previous is not None and isinstance(previous.base, SpatialController):
        basis = previous
    elif arm == "archived_effects" and stored:
        basis = restore(stored, horizon)
    if previous is not None:
        proof = normalized_audit(world, previous, reference, 1024, 1, 0.0)
        incumbent = proof["bound"] > 0
    else:
        incumbent = False
    if basis is None:
        return previous if incumbent else None, incumbent, False, False
    checked = CheckedTrials(world)
    replacement = recollect(checked, basis, RECOVERY_BUDGET, f"revalidate:{seed}")
    if replacement is None:
        return previous if incumbent else None, incumbent, False, False
    if incumbent and not paired_repair(checked, replacement, previous, RECOVERY_BUDGET - (2 * horizon + 16), 2):
        return previous, True, True, False
    proof = normalized_audit(world, replacement, reference, RECOVERY_BUDGET, 3, 0.0)
    if proof["bound"] > 0:
        return replacement, incumbent, True, True
    return previous if incumbent else None, incumbent, True, False


def case(family, draw):
    seed = f"stored-structure:{family}:{draw}"
    selected, stored = archive(family, seed)
    for mode in REGIMES:
        for arm in ARMS:
            checking = known(family, mode, f"checking:{seed}")
            try:
                candidate, incumbent, proposal, replaced = revise(checking, seed, arm, selected, stored)
                cost = checking.spent
            finally:
                checking.close()
            evaluation = known(family, mode, f"evaluation:{seed}")
            try:
                cap = evaluation.interface.horizon + 1
                released = candidate is not None
                value = (mean(episode(evaluation, evaluation.spent + cap, candidate).returned for _ in range(32))
                         if released else evaluation.interface.fixed_retreat)
            finally:
                evaluation.close()
            yield dict(family=family, draw=draw, regime=mode, arm=arm, archive=stored is not None,
                       old_certified=selected is not None, same_model=stored == selected and selected is not None,
                       incumbent=incumbent, proposed=proposal, repaired=replaced, released=released, value=value, interactions=cost)


def develop(family, shard, output):
    rows = [row for draw in DRAWS[shard::4] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [row for row in rows if row["regime"] == mode and row["arm"] == arm]
            summary.append(dict(family=family, regime=mode, arm=arm, draws=len(group), **{field: sum(row[field] for row in group)
                                for field in ("archive", "same_model", "old_certified", "incumbent", "proposed", "repaired", "released")},
                                **{field: mean(row[field] for row in group) for field in ("value", "interactions")}))
    write_csv(output / "effect-archive.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)

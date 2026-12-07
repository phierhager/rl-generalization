"""Test planning with the same identified effects before and after reversing search."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from online_study.learning import Controller, Representation
from wide_transfer.archive_companion import DRAW_BASE, DRAWS, SHARDS, lock
from wide_transfer.archive_companion_panel import FAMILY, HORIZON, TopSpinEpisodes, regimes
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.inverse_spatial_search import InverseSearch
from wide_transfer.latent_board import LatentController, restore
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.transport_learner import Translated


SOURCE_SHARDS = range(8)
ARMS = ("released_controller", "forward_search", "inverse_search")
EVALUATION_RESETS = 32


def composition(record):
    if record is None:
        return None, None
    controller = model = restore(record, HORIZON)
    while isinstance(model, (DeadlineController, Translated)):
        model = model.base
    if not isinstance(model, (SpatialController, LatentController)):
        return controller, None
    return controller, model


def source_proposal(row):
    learner = row["learner"]
    stationary = row["regime"] == "stationary"
    start = 0 if stationary else row["switch"]
    cutoff = BUDGET.initial if stationary else row["cutoff"]
    for cycle in reversed(learner["cycles"]):
        if cycle["start"] < start or cycle["finish"] > cutoff:
            continue
        for name in ("archived_effects", "spatial"):
            key = cycle.get("bank", {}).get(name)
            record = learner["records"].get(key)
            _, model = composition(record)
            if model is not None and InverseSearch(model.search).eligible:
                return record, name
    return None, None


def candidate(record, inverse):
    policy, model = composition(record)
    if model is None:
        return policy, None
    search = InverseSearch(model.search)
    if search.eligible and inverse:
        model.search = search
    return policy, search if search.eligible and inverse else None


def evaluate(mode, seed, record, inverse):
    world = TopSpinEpisodes(FAMILY, mode, 0, f"audit:{seed}")
    try:
        floor = world.interface.fixed_retreat
        if record is None:
            return dict(approved=False, value=floor, released=floor, nodes=0, queries=0, hits=0)
        policy, _ = candidate(record, inverse)
        reference = Controller(Representation(), world.interface.fallback)
        proof = normalized_audit(world, policy, reference, 4096, 1, 0.0)
    finally:
        world.close()
    tested, reverse = candidate(record, inverse)
    values = []
    for sample in range(EVALUATION_RESETS):
        world = TopSpinEpisodes(FAMILY, mode, 0, f"score-{sample}:{seed}")
        try:
            values.append(episode(world, HORIZON + 1, tested).returned)
        finally:
            world.close()
    value = mean(values)
    approved = proof["bound"] > 0
    return dict(approved=approved, value=value, released=value if approved else floor,
                nodes=len(reverse.predecessors or {}) if reverse else 0,
                queries=reverse.queries if reverse else 0, hits=reverse.hits if reverse else 0)


def case(row):
    mode, draw = row["regime"], row["draw"]
    key = row["checkpoints"]["initial" if mode == "stationary" else str(RECOVERY)]["policy"]
    released = row["learner"]["records"].get(key)
    proposal, source = source_proposal(row)
    seed = f"inverse-search-development:{FAMILY}:{draw}:{mode}"
    for arm in ARMS:
        record = released if arm == "released_controller" or proposal is None else proposal
        report = evaluate(mode, seed, record, arm == "inverse_search" and proposal is not None)
        yield dict(family=FAMILY, draw=draw, regime=mode, arm=arm, source=source, **report)


def develop(source, shard, output):
    digest = lock()
    name = f"{FAMILY}-{shard}.jsonl.gz"
    paths = list(source.rglob(name))
    if len(paths) != 1:
        raise ValueError(f"expected one registered input shard named {name}")
    path = paths[0]
    rows = list(read_records(path))
    expected = {(mode, draw) for mode in regimes(FAMILY) for draw in range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)}
    if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
        raise ValueError(f"source shard failed verification: {name}")
    if len(rows) != len(expected) or {(r['regime'], r['draw']) for r in rows} != expected:
        raise ValueError(f"source shard has unexpected evaluation identities: {name}")
    if any(r["family"] != FAMILY or r["learner"]["spent"] != TOTAL or r["learner"]["blocked"] for r in rows):
        raise ValueError(f"source shard has invalid learner evaluation: {name}")
    records = [result for row in rows for result in case(row)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", records)
    cells = []
    for mode in regimes(FAMILY):
        for arm in ARMS:
            group = [r for r in records if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(regime=mode, arm=arm, draws=len(group), eligible=sum(r["source"] is not None for r in group),
                              approved=sum(r["approved"] for r in group), **{name: mean(r[name] for r in group) for name in
                              ("value", "released", "nodes", "queries", "hits")}))
    write_csv(output / "inverse-search.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--shard", type=int, choices=SOURCE_SHARDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.input, args.shard, args.output)

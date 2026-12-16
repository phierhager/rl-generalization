"""Compare learning from live incumbent trajectories and protected exploration."""

import argparse
from dataclasses import replace
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from online_study.learning import PairedAudit
from wide_transfer import transport_study
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach, restore
from wide_transfer.transport_panel import TransportEpisodes, regimes
from wide_transfer.typed_portfolio import PortfolioFit


FAMILIES = ("finger", "taxi")
ARMS = ("protected", "incumbent_mix")
SHARDS, COHORT = 4, 32


def load_incumbents(family, shard, directory):
    digest = transport_study.lock()
    base = transport_study.DRAW_BASE
    keys, incumbents = set(), {}
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified fifth-panel shard: {path.name}")
        for row in rows:
            key = row["family"], row["regime"], row["draw"]
            learned = row["learner"]
            if key in keys or learned["spent"] != transport_study.TOTAL or learned["blocked"]:
                raise ValueError(f"invalid fifth-panel draw: {key}")
            keys.add(key)
            if row["regime"] == "stationary" and learned["initial"] is not None:
                incumbents[row["draw"]] = learned["records"][learned["initial"]]
    expected = {(family, regime, draw) for regime in regimes(family) for draw in range(base, base + transport_study.DRAWS)}
    if keys != expected or len(incumbents) < COHORT:
        raise ValueError("fifth-panel source family or incumbent cohort is incomplete")
    return [(draw, incumbents[draw]) for draw in sorted(incumbents)[:COHORT][shard::SHARDS]]


def collect(world, model, incumbent, arm):
    midpoint, limit = BUDGET.fit // 2, BUDGET.fit
    model.advance(world, midpoint, effort=midpoint)
    if arm == "protected":
        model.advance(world, limit, effort=limit - midpoint)
        return 0
    count = 0
    cap = world.interface.horizon + 1
    while world.spent + cap <= limit:
        realized = episode(world, limit, incumbent)
        physical = realized.trace[:-1] if realized.trace[-1][1] == world.interface.fallback else realized.trace
        model.explore.replay(replace(realized, trace=physical))
        model.learn(realized)
        count += 1
        model.advance(world, min(limit, world.spent + cap), effort=cap)
    model.advance(world, limit, effort=0)
    return count


def compare_returns(world, candidate, incumbent, limit):
    proof = PairedAudit(1)
    checked = CheckedTrials(world)
    base = world.baseline
    cap = 2 * (world.interface.horizon + 1)
    try:
        while world.spent + cap <= limit:
            old = episode(checked, limit, incumbent)
            new = episode(checked, limit, candidate)
            if old.alarm or new.alarm:
                break
            proof.add((new.returned - base) / (1 - base), (old.returned - base) / (1 - base))
            bound = proof.positive_bound()
            if bound > 0:
                return bound * (1 - base), len(proof.differences)
    except EnvelopeBreach:
        return 0.0, len(proof.differences)
    return 0.0, len(proof.differences)


def test_policy(family, seed, policy):
    world = TransportEpisodes(family, "stationary", 0, f"test:{seed}")
    try:
        horizon = world.interface.horizon
        return mean(episode(world, world.spent + horizon + 1, policy).returned for _ in range(32))
    finally:
        world.close()


def case(family, draw, record, arm):
    seed = f"incumbent-learning:{family}:{draw}"
    world = TransportEpisodes(family, "stationary", 0, f"fit:{seed}")
    try:
        incumbent = restore(record, world.interface.horizon)
        model = PortfolioFit(world.interface, seed, world.baseline)
        count = collect(world, model, incumbent, arm)
        discovered = sum(trial.returned > world.baseline for trial in model.trials)
        bank = {name: DeadlineController(policy) for name, policy in model.bank().items()}
    finally:
        world.close()
    checking = TransportEpisodes(family, "stationary", 0, f"check:{seed}")
    try:
        name, _ = select(checking, bank, BUDGET.screen)
        bound, pairs = compare_returns(checking, bank[name], incumbent, BUDGET.repair_total)
    finally:
        checking.close()
    proposed = test_policy(family, seed, bank[name])
    reference = test_policy(family, seed, incumbent)
    return dict(family=family, draw=draw, arm=arm, incumbent_episodes=count, discovered=discovered,
                audited_pairs=pairs, replaced=bound > 0, incumbent_value=reference, proposed_value=proposed,
                release_value=proposed if bound > 0 else reference, proof_margin=bound)


def develop(family, shard, directory, output):
    rows = [case(family, draw, record, arm) for draw, record in load_incumbents(family, shard, directory) for arm in ARMS]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        metrics = {field: mean(row[field] for row in group) for field in
                   ("incumbent_episodes", "discovered", "audited_pairs", "incumbent_value", "proposed_value", "release_value")}
        summary.append(dict(family=family, arm=arm, draws=len(group), replaced=sum(row["replaced"] for row in group), **metrics))
    write_csv(output / "incumbent-learning.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.input, args.output)

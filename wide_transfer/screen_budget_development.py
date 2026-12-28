"""Test spending a faster guarded audit's interaction savings on policy selection."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from online_study.learning import Controller, Representation
from wide_transfer import transport_study
from wide_transfer.core import select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.evidence_budget import BUDGET, audit
from wide_transfer.guarded_screen import screen_with_coverage
from wide_transfer.transport_learner import restore
from wide_transfer.transport_panel import TransportEpisodes, regimes


FAMILIES = ("finger", "taxi")
ARMS = (("short_split", False, False), ("short_normalized", False, True),
        ("long_split", True, False), ("long_normalized", True, True))
ADAPTIVE = ("adaptive_normalized", False, True)
ORDER = ("feedback", "compact", "partial_pool", "context", "history")
LIMIT, SHARDS = 4096, 4


def load_banks(family, shard, directory, adaptive):
    digest = transport_study.lock()
    base = transport_study.DRAW_BASE
    offset = 32 if adaptive else 0
    requested = set(range(base + offset + shard, base + offset + 32, SHARDS))
    all_draws, chosen = set(), {}
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified fifth-panel shard: {path.name}")
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity in all_draws or row["learner"]["spent"] != transport_study.TOTAL or row["learner"]["blocked"]:
                raise ValueError(f"invalid fifth-panel draw: {identity}")
            all_draws.add(identity)
            if row["regime"] == "stationary" and row["draw"] in requested:
                learner = row["learner"]
                bank = learner["cycles"][0]["bank"]
                if set(bank) - set(ORDER):
                    raise ValueError("unexpected initial candidate bank")
                chosen[row["draw"]] = {name: learner["records"][bank[name]] for name in ORDER if name in bank}
    expected = {(family, regime, draw) for regime in regimes(family) for draw in range(base, base + transport_study.DRAWS)}
    if all_draws != expected or set(chosen) != requested:
        raise ValueError("fifth-panel source family is incomplete")
    return chosen


def case(family, draw, bank, arms):
    seed = f"screen-budget:{family}:{draw}"
    evaluation = {name: transport_study.score(family, "stationary", f"evaluation:{seed}", policy)
                  for name, policy in bank.items()}
    best = max(bank, key=lambda name: evaluation[name]["rank"])
    for arm, extended, normalized in arms:
        world = TransportEpisodes(family, "stationary", 0, f"checking:{seed}")
        try:
            horizon = world.interface.horizon
            guardian = Controller(Representation(), world.interface.fallback)
            candidates = {name: restore(policy, horizon) for name, policy in bank.items()}
            reserve = max(384, 6 * (horizon + 1) + 2 * BUDGET.reference_trials)
            short = max(horizon + 1, reserve // 3)
            long = min(BUDGET.screen, 2 * len(candidates) * (horizon + 1))
            if arm == ADAPTIVE[0]:
                name, scores = screen_with_coverage(world, candidates, short, long)
            else:
                name, scores = select(world, candidates, long if extended else short)
            used = world.spent
            candidate = candidates[name]
            if normalized:
                proof = normalized_audit(world, candidate, guardian, LIMIT, 1, 0.0)
            else:
                proof = audit(world, candidate, guardian, LIMIT, BUDGET.reference_trials, 1)
            cost, baseline = world.spent, world.baseline
        finally:
            world.close()
        approved = proof["reason"] == "gain" and proof["bound"] > 0
        value = evaluation[name]["validation"]
        yield dict(family=family, draw=draw, arm=arm, approved=approved, screened=sum(bool(x) for x in scores.values()),
                   screen_cost=used, interactions=cost, value=value, bank_value=evaluation[best]["validation"],
                   gain=(value - baseline) / (1 - baseline) if approved else 0.0)


def develop(family, shard, directory, output, adaptive):
    banks = load_banks(family, shard, directory, adaptive)
    arms = (*ARMS, ADAPTIVE) if adaptive else ARMS
    rows = [row for draw, bank in sorted(banks.items()) for row in case(family, draw, bank, arms)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for arm, _, _ in arms:
        group = [row for row in rows if row["arm"] == arm]
        stats = {field: mean(row[field] for row in group) for field in
                 ("bank_value", "screened", "screen_cost", "interactions", "value", "gain")}
        summary.append(dict(family=family, arm=arm, draws=len(group), approved=sum(row["approved"] for row in group), **stats))
    write_csv(output / "screen-budget.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adaptive", action="store_true")
    args = parser.parse_args()
    develop(args.family, args.shard, args.input, args.output, args.adaptive)

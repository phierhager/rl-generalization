"""Test offline certificates on policies omitted from a native logging mixture."""

import argparse
from functools import partial
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_success_memory_development import INVENTORY, WORLDS as NATIVE_WORLDS
from wide_transfer.replanning_fit import ReplanningFit, restore
from wide_transfer.stochastic_decisions import run
from wide_transfer.structured_panel import StructuredEpisodes
from wide_transfer.trajectory_certificate import certify
from wide_transfer.trajectory_screen_development import collect, follows


WORLDS = {"breakout": NATIVE_WORLDS["breakout"], INVENTORY: NATIVE_WORLDS[INVENTORY], "reacher": StructuredEpisodes}
REGIMES = ("stationary", "dynamics")
DRAWS = range(1054700, 1054708)
SHARDS = 4
LOG_BUDGET = 65536
ASSESSMENT_RESETS = 32
CAP = 2.0


def fit_bank(make, family, mode, seed):
    world = make(family, mode, 0, f"fit:{seed}")
    try:
        fit = partial(ReplanningFit, previous={}, archives={})
        learned = run(world, seed, BUDGET.initial, fit_factory=fit)
        if world.blocked or world.spent != BUDGET.initial:
            raise ValueError("the bank fit exceeded the native action or interaction budget")
        cycle = next((c for c in learned["cycles"] if c.get("bank")), None)
        identities = list(dict.fromkeys(cycle["bank"].values())) if cycle else []
        return world.interface.fixed_retreat, world.interface.horizon, identities, learned["records"]
    finally:
        world.close()


def matching(records, trial, horizon):
    return tuple(follows(restore(record, horizon), trial) for record in records)


def compare(make, family, mode, draw):
    seed = f"trajectory-overlap:{family}:{draw}"
    floor, horizon, identities, record_bank = fit_bank(make, family, mode, seed)
    summary = dict(family=family, regime=mode, draw=draw, bank=len(identities), candidates=0, logs=0, interactions=0,
                   protected_positive=0, bounded_positive=0, bounded_safe=0, protected_novel=0, bounded_novel=0,
                   protected_value=floor, bounded_value=floor, protected_unsupported=0.0, bounded_unsupported=0.0)
    if len(identities) < 2:
        return summary, []

    randomness = Random(f"logging-bank:{seed}")
    randomness.shuffle(identities)
    split = len(identities) // 2
    loggers = [record_bank[key] for key in identities[:split]]
    candidates = [record_bank[key] for key in identities[split:]]
    count = LOG_BUDGET // (horizon + 1)
    choices = tuple(randomness.randrange(split) for _ in range(count))
    episodes = tuple(collect(make, family, mode, seed, loggers, choices))
    spends = [1 + len(trial.trace) for trial, _ in episodes]
    if sum(spends) > LOG_BUDGET:
        raise ValueError("the logged mixture exceeded its independent interaction budget")

    payouts, probabilities, matches = [], [], []
    for chosen, (trial, length) in zip(choices, episodes, strict=True):
        used = matching(loggers, trial, length)
        if not used[chosen]:
            raise ValueError("the known logger did not reproduce its own observed actions")
        payouts.append(trial.returned)
        probabilities.append(sum(used) / split)
        matches.append(matching(candidates, trial, length))

    rows = []
    tail = .05 / (6 * len(candidates))
    for index, agreements in enumerate(zip(*matches, strict=True)):
        protected = certify(payouts, agreements, probabilities, floor, floor, CAP, tail)
        bounded = certify(payouts, agreements, probabilities, floor, 0, CAP, tail)
        validation = collect(make, family, mode, f"validation:{seed}", candidates, (index,) * ASSESSMENT_RESETS)
        obtained, unknown = [], []
        for trial, length in validation:
            obtained.append(trial.returned)
            unknown.append(not any(matching(loggers, trial, length)))
        rows.append(dict(family=family, regime=mode, draw=draw, policy=identities[split + index], n_log=count,
                         loggers=split, covered_mass=bounded.mean_covered_mass, coverage_lower=bounded.covered_mass_lower,
                         logged_matches=sum(agreements), protected_lower=protected.gain_lower,
                         bounded_lower=bounded.gain_lower, bounded_harm_upper=bounded.harm_upper,
                         assessed_return=mean(obtained), assessed_unsupported=mean(unknown),
                         assessed_harm=sum(value < floor for value in obtained)))

    protected = [row for row in rows if row["protected_lower"] > 0]
    positive = [row for row in rows if row["bounded_lower"] > 0]
    bounded = [row for row in positive if row["bounded_harm_upper"] <= .05]
    for name, eligible, key in (("protected", protected, "protected_lower"), ("bounded", bounded, "bounded_lower")):
        selected = max(eligible, key=lambda row: row[key], default=None)
        if selected is not None:
            summary[f"{name}_value"] = selected["assessed_return"]
            summary[f"{name}_unsupported"] = selected["assessed_unsupported"]
        summary[f"{name}_novel"] = sum(row["assessed_unsupported"] > 0 for row in eligible)
    summary.update(candidates=len(rows), logs=count, interactions=sum(spends), protected_positive=len(protected),
                   bounded_positive=len(positive), bounded_safe=len(bounded))
    return summary, rows


def study(family, shard, output):
    results, records = [], []
    for draw in DRAWS[shard::SHARDS]:
        for mode in REGIMES:
            result, candidates = compare(WORLDS[family], family, mode, draw)
            results.append(result)
            records.extend(candidates)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", results)
    write_csv(output / "candidates.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)

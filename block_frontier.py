"""Measure how limits on interacting deviations move the offline improvement frontier."""

import argparse
import random
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from frontier import (
    MIN_GAIN,
    Candidate,
    Outcomes,
    Value,
    advance,
    confidence_interval,
    empirical_frontier,
    gain,
    write_rows,
)


BASE_RETENTION = 0.8
SOURCE = (0.98, 0.12)
SHIFT_ALLOWANCE = 0.025
TARGETS = {
    "invariant": SOURCE,
    "within_bound": (0.955, 0.145),
    "outside_bound": (0.76, 0.12),
}
SEED = 12100
SOURCE_TRIALS = (256, 4096)
RATES = tuple(index / 40 for index in range(1, 41))
METHODS = (
    ("target_only", False),
    ("plug_in", False),
    ("joint_bound", False),
    ("joint_bound_one_per_block", True),
    ("oracle", False),
    ("oracle_one_per_block", True),
)


@dataclass(frozen=True)
class Blocks:
    size: int
    count: int

    @property
    def baseline(self):
        return BASE_RETENTION ** self.count

    def evaluate(self, rate, model, one_per_block):
        if one_per_block:
            once = self.size * rate
            if once > 1:
                raise ValueError("An at-most-one plan has rate at most the inverse of block size.")
            never = 1 - once
            repeat = 0.0
        else:
            never = (1 - rate) ** self.size
            once = self.size * rate * (1 - rate) ** (self.size - 1)
            repeat = max(0.0, 1 - never - once)
        retention = BASE_RETENTION * never + model[0] * once + model[1] * repeat
        live_sum, final = advance(1.0, retention, 0.0, self.count)
        active = live_sum / self.count
        return Value(final, rate * active, active)


@dataclass(frozen=True)
class Estimate:
    score_model: tuple[float, float]
    upper_model: tuple[float, float] | None = None


def fit_log(seed, trials):
    rng = random.Random(f"block:{seed}")
    counts = tuple(rng.binomialvariate(trials, p) for p in SOURCE)
    direct = Estimate((0.0, 0.0), (1.0, 1.0))
    plug_in = Estimate(tuple(count / trials for count in counts))
    intervals = [confidence_interval(count, trials, len(SOURCE)) for count in counts]
    bound = Estimate(
        tuple(max(0.0, low - SHIFT_ALLOWANCE) for low, _ in intervals),
        tuple(min(1.0, high + SHIFT_ALLOWANCE) for _, high in intervals),
    )
    return {
        "target_only": direct,
        "plug_in": plug_in,
        "joint_bound": bound,
        "joint_bound_one_per_block": bound,
    }


def evaluate_draws(blocks, truth, estimates, one_per_block):
    all_rates = RATES
    if one_per_block:
        cap = 1 / blocks.size
        all_rates = tuple(rate for rate in RATES if rate < cap) + (cap,)
    baseline = blocks.evaluate(0.0, truth, one_per_block)
    largest = [None] * len(estimates)
    rate_stats = {}
    for rate in all_rates:
        true = blocks.evaluate(rate, truth, one_per_block)
        true_gain = gain(true.return_, baseline.return_)
        state_shift = abs(true.active_mass - baseline.active_mass)
        outcomes = Outcomes()
        for index, estimate in enumerate(estimates):
            predicted = blocks.evaluate(rate, estimate.score_model, one_per_block).return_
            score = gain(predicted, baseline.return_)
            width = None
            if estimate.upper_model is not None:
                upper = blocks.evaluate(rate, estimate.upper_model, one_per_block).return_
                width = upper - predicted
            candidate = Candidate(0, rate, score, width, true_gain, true.alternative_mass, state_shift)
            accepted = score >= MIN_GAIN
            outcomes.add(candidate, accepted, conflicts=0)
            if accepted:
                largest[index] = candidate
        rate_stats[rate] = outcomes, true_gain, true.alternative_mass
    frontier = Outcomes()
    for candidate in largest:
        frontier.add(candidate, candidate is not None, conflicts=0)
    return frontier, rate_stats


def run_study(replicates):
    frontiers = []
    curves = []
    for trials in SOURCE_TRIALS:
        logs = [fit_log(seed, trials) for seed in range(SEED, SEED + replicates)]
        for world, size, count in product(TARGETS, (2, 3, 4), (1, 4, 8)):
            truth = TARGETS[world]
            blocks = Blocks(size, count)
            oracle = Estimate(truth, truth)
            evaluated_models = [dict(log, oracle=oracle, oracle_one_per_block=oracle) for log in logs]
            for method, one_per_block in METHODS:
                estimates = [model[method] for model in evaluated_models]
                frontier, rate_stats = evaluate_draws(blocks, truth, estimates, one_per_block)
                key = {"world": world, "source_trials": trials, "block_size": size, "blocks": count,
                       "method": method}
                reversed_rates = ((rate, rate_stats[rate][0]) for rate in reversed(rate_stats))
                reliable_rate, reliable_mass = empirical_frontier(reversed_rates)
                frontiers.append(dict(key, **frontier.row(unsupported=True),
                                      empirical_frontier_rate=reliable_rate,
                                      empirical_frontier_mass=reliable_mass))
                for rate, (outcomes, true_gain, exposure) in rate_stats.items():
                    curves.append(dict(key, rate=rate, true_candidate_gain=true_gain,
                                       true_candidate_mass=exposure, **outcomes.row(unsupported=True)))
    return frontiers, curves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=128)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("Replicate count must be positive.")
    frontiers, curves = run_study(args.replicates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "block_frontiers.csv", frontiers)
    write_rows(args.output_dir / "block_rate_curves.csv", curves)
    print(f"Wrote {len(frontiers)} block frontier summaries and {len(curves)} block rate-curve rows")


if __name__ == "__main__":
    main()

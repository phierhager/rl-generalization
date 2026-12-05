"""Run the registered offline policy-improvement experiment with exact MDP evaluation."""

import argparse
import csv
import json
import math
import platform
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path


SAFE_RETENTION = 0.94
SAFE_REWARD = 0.78
SOURCE_RETENTION = (0.975, 0.961, 0.950, 0.938, 0.925, 0.910, 0.900, 0.880)
SHIFT_RADIUS = 0.12
SOURCE_TRIALS = (256, 4096)
TARGET_TRIALS = (0, 64, 4096)
HORIZONS = (1, 4, 12, 24)
RATES = tuple(index / 8 for index in range(1, 9))
ALPHA = 0.05
MIN_GAIN = 0.005
PILOT_SEED = 7100
OPTIMIZATION_SEED = 9100


@dataclass(frozen=True)
class Task:
    reward: str
    recovery: float


TASKS = tuple(Task(reward, recovery) for reward, recovery in product(
    ("dense", "terminal"), (0.0, 0.35)
))


@dataclass(frozen=True)
class Value:
    return_: float
    alternative_mass: float
    active_mass: float


def advance(initial_active, retention, recovery, length):
    """Return the sum of active-state occupancies and the final occupancy."""
    ratio = retention - recovery
    if ratio == 1:
        return initial_active * length, initial_active
    equilibrium = recovery / (1 - ratio)
    power = ratio ** length
    offset = initial_active - equilibrium
    active_sum = length * equilibrium + offset * (1 - power) / (1 - ratio)
    return active_sum, equilibrium + offset * power


def evaluate(task, horizon, prefix, rate, alternative_retention):
    """Evaluate a fixed prefix policy and its safe suffix in the named model."""
    alternative_retention = max(task.recovery, alternative_retention)
    retention = SAFE_RETENTION + rate * (alternative_retention - SAFE_RETENTION)
    prefix_active, end_prefix = advance(1.0, retention, task.recovery, prefix)
    suffix_active, end_active = advance(
        end_prefix, SAFE_RETENTION, task.recovery, horizon - prefix
    )
    if task.reward == "terminal":
        return_ = end_active
    else:
        reward = SAFE_REWARD + rate * (1 - SAFE_REWARD)
        return_ = (reward * prefix_active + SAFE_REWARD * suffix_active) / horizon
    return Value(return_, rate * prefix_active / horizon, (prefix_active + suffix_active) / horizon)


@dataclass(frozen=True)
class Log:
    source_trials: int
    target_trials: int
    source_successes: tuple[int, ...]
    target_successes: tuple[int, ...]


def log_counts(seed, source_trials, target_trials, target_retention):
    """Sample sufficient statistics from independent first transitions in logged episodes."""
    source = random.Random(f"source:{seed}")
    target = random.Random(f"target:{seed}")
    return Log(
        source_trials,
        target_trials,
        tuple(source.binomialvariate(source_trials, p) for p in SOURCE_RETENTION),
        tuple(target.binomialvariate(target_trials, p) for p in target_retention),
    )


def confidence_interval(successes, trials, actions):
    """Use a joint error budget across both contexts and every action."""
    if trials == 0:
        return 0.0, 1.0
    estimate = successes / trials
    radius = math.sqrt(math.log(4 * actions / ALPHA) / (2 * trials))
    return max(0.0, estimate - radius), min(1.0, estimate + radius)


def transfer_intervals(source, target, shift_radius):
    intervals = []
    conflicts = 0
    for (source_low, source_high), (target_low, target_high) in zip(source, target, strict=True):
        low = max(target_low, source_low - shift_radius)
        high = min(target_high, source_high + shift_radius)
        if low > high:
            low, high = target_low, target_high
            conflicts += 1
        intervals.append((low, high))
    return intervals, conflicts


@dataclass(frozen=True)
class Proposal:
    action: int
    score_retention: float
    upper_retention: float | None = None
    conflicts: int = 0


def best_proposal(intervals, conflicts=0):
    # All alternatives have the same known reward. Return increases with retention.
    action = max(range(len(intervals)), key=lambda index: intervals[index][0])
    return Proposal(action, *intervals[action], conflicts)


def fit_proposals(log):
    action_count = len(log.source_successes)
    source = [confidence_interval(successes, log.source_trials, action_count)
              for successes in log.source_successes]
    target = [confidence_interval(successes, log.target_trials, action_count)
              for successes in log.target_successes]
    pooled = tuple(
        (source_count + target_count) / (log.source_trials + log.target_trials)
        for source_count, target_count in zip(log.source_successes, log.target_successes, strict=True)
    )
    plug_in = max(range(action_count), key=pooled.__getitem__)
    return {
        "plug_in": Proposal(plug_in, pooled[plug_in]),
        "target_only": best_proposal(target),
        "exact_transfer": best_proposal(*transfer_intervals(source, target, 0.0)),
        "bounded_transfer": best_proposal(*transfer_intervals(source, target, SHIFT_RADIUS)),
    }, pooled[0]


def gain(return_, baseline):
    difference = return_ - baseline
    return 0.0 if abs(difference) < 1e-12 else difference


@dataclass(frozen=True)
class Candidate:
    action: int
    rate: float
    score: float
    bound_width: float | None
    true_gain: float
    alternative_mass: float
    state_shift: float


def assess(task, horizon, prefix, rate, proposal, true_retention, baseline):
    estimated = evaluate(task, horizon, prefix, rate, proposal.score_retention)
    true = evaluate(task, horizon, prefix, rate, true_retention)
    width = None
    if proposal.upper_retention is not None:
        upper = evaluate(task, horizon, prefix, rate, proposal.upper_retention)
        width = upper.return_ - estimated.return_
    return Candidate(
        proposal.action, rate, gain(estimated.return_, baseline.return_), width,
        gain(true.return_, baseline.return_), true.alternative_mass,
        abs(true.active_mass - baseline.active_mass),
    )


@dataclass
class Moments:
    count: int = 0
    total: float = 0.0
    squared: float = 0.0

    def add(self, value):
        self.count += 1
        self.total += value
        self.squared += value * value

    @property
    def mean(self):
        return self.total / self.count if self.count else None

    @property
    def standard_error(self):
        if self.count < 2:
            return None
        centered = max(0, self.squared - self.total ** 2 / self.count)
        return math.sqrt(centered / (self.count * (self.count - 1)))


def wilson(successes, trials):
    if trials == 0:
        return None, None
    z = 1.959963984540054
    fraction = successes / trials
    denominator = 1 + z * z / trials
    midpoint = (fraction + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt((fraction * (1 - fraction) + z * z / (4 * trials)) / trials)
    radius /= denominator
    return max(0.0, midpoint - radius), min(1.0, midpoint + radius)


@dataclass
class Outcomes:
    gains: Moments = field(default_factory=Moments)
    scores: Moments = field(default_factory=Moments)
    widths: Moments = field(default_factory=Moments)
    deployed_actions: Counter = field(default_factory=Counter)
    harm: int = 0
    rate_sum: float = 0.0
    alternative_mass_sum: float = 0.0
    state_shift_sum: float = 0.0
    conflicts: int = 0

    def add(self, candidate, accepted, conflicts):
        self.conflicts += conflicts
        self.gains.add(candidate.true_gain if accepted else 0.0)
        if candidate is not None:
            self.scores.add(candidate.score)
            if candidate.bound_width is not None:
                self.widths.add(candidate.bound_width)
        if accepted:
            self.harm += candidate.true_gain < 0
            self.deployed_actions[candidate.action] += 1
            self.rate_sum += candidate.rate
            self.alternative_mass_sum += candidate.alternative_mass
            self.state_shift_sum += candidate.state_shift

    def row(self, unsupported):
        count = self.gains.count
        deployed = self.deployed_actions.total()
        low, high = wilson(self.harm, deployed)
        disagreement = None
        if deployed > 1:
            same = sum(n * (n - 1) for n in self.deployed_actions.values())
            disagreement = 1 - same / (deployed * (deployed - 1))
        return {
            "draws": count,
            "deployments": deployed,
            "harmful_deployments": self.harm,
            "harm_given_deployment": self.harm / deployed if deployed else None,
            "harm_wilson_low": low,
            "harm_wilson_high": high,
            "mean_gain": self.gains.mean,
            "gain_mcse": self.gains.standard_error,
            "mean_deployed_rate": self.rate_sum / count,
            "mean_alternative_mass": self.alternative_mass_sum / count,
            "mean_unsupported_mass": self.alternative_mass_sum / count if unsupported else 0.0,
            "mean_state_shift": self.state_shift_sum / count,
            "mean_score": self.scores.mean,
            "mean_bound_width": self.widths.mean,
            "action_disagreement": disagreement,
            "mean_transfer_conflicts": self.conflicts / count,
        }


@dataclass
class PredictionError:
    signed: Moments = field(default_factory=Moments)
    absolute: Moments = field(default_factory=Moments)

    def add(self, prediction, true):
        error = prediction - true
        self.signed.add(error)
        self.absolute.add(abs(error))


@dataclass(frozen=True, order=True)
class Condition:
    reward: str
    recovery: float
    target_shift: float
    source_trials: int
    target_trials: int
    horizon: int
    prefix: int

    def row(self):
        return vars(self)


def run_pilot(replicates):
    frontiers = defaultdict(Outcomes)
    rates = defaultdict(Outcomes)
    fixed_policy = defaultdict(PredictionError)
    for shift, n_source, n_target in product((0.0, SHIFT_RADIUS), SOURCE_TRIALS, TARGET_TRIALS):
        truth = tuple(retention - shift for retention in SOURCE_RETENTION)
        oracle = best_proposal(list(zip(truth, truth)))
        for seed in range(PILOT_SEED, PILOT_SEED + replicates):
            log = log_counts(seed, n_source, n_target, truth)
            proposals, fixed_point = fit_proposals(log)
            proposals["oracle"] = oracle
            for task, horizon in product(TASKS, HORIZONS):
                baseline = evaluate(task, horizon, 0, 0.0, SAFE_RETENTION)
                for prefix in sorted({1, min(4, horizon), horizon}):
                    condition = Condition(
                        task.reward, task.recovery, shift, n_source, n_target, horizon, prefix
                    )
                    predicted = evaluate(task, horizon, prefix, 0.5, fixed_point)
                    actual = evaluate(task, horizon, prefix, 0.5, truth[0])
                    fixed_policy[condition].add(predicted.return_, actual.return_)
                    for method, proposal in proposals.items():
                        largest = None
                        for rate in RATES:
                            candidate = assess(
                                task, horizon, prefix, rate, proposal, truth[proposal.action], baseline
                            )
                            accepted = candidate.score >= MIN_GAIN
                            rates[condition, method, rate].add(candidate, accepted, proposal.conflicts)
                            if accepted:
                                largest = candidate
                        frontiers[condition, method].add(
                            largest, largest is not None, proposal.conflicts
                        )
    return frontiers, rates, fixed_policy


def frontier_rows(frontiers, rates):
    for (condition, method), outcomes in sorted(frontiers.items()):
        unsupported = condition.target_trials == 0
        row = outcomes.row(unsupported)
        reliable_rate, reliable_mass = empirical_frontier(
            (rate, rates[condition, method, rate]) for rate in reversed(RATES)
        )
        yield dict(condition.row(), method=method, **row,
                   empirical_frontier_rate=reliable_rate, empirical_frontier_mass=reliable_mass)


def empirical_frontier(descending_rates):
    for rate, stats in descending_rates:
        deployed = stats.deployed_actions.total()
        if deployed and stats.harm / deployed <= 0.05 and stats.gains.mean >= MIN_GAIN:
            return rate, stats.alternative_mass_sum / stats.gains.count
    return 0.0, 0.0


def rate_rows(rates):
    for (condition, method, rate), outcomes in sorted(rates.items()):
        yield dict(condition.row(), method=method, rate=rate,
                   **outcomes.row(condition.target_trials == 0))


def fixed_policy_rows(errors):
    for condition, error in sorted(errors.items()):
        yield dict(
            condition.row(), draws=error.signed.count, mean_signed_error=error.signed.mean,
            signed_error_mcse=error.signed.standard_error, mean_absolute_error=error.absolute.mean,
        )


def optimization_rows(replicates):
    task = Task("terminal", 0.0)
    baseline = evaluate(task, 12, 0, 0.0, SAFE_RETENTION).return_
    true_gain = gain(evaluate(task, 12, 12, 0.75, 0.935).return_, baseline)
    budgets = (1, 2, 4, 8, 16, 32)
    for trials in (64, 512):
        errors = {budget: Moments() for budget in budgets}
        selection_bias = {budget: Moments() for budget in budgets}
        plug_in_accepts = Counter()
        bound_accepts = Counter()
        for seed in range(OPTIMIZATION_SEED, OPTIMIZATION_SEED + replicates):
            rng = random.Random(f"optimization:{seed}")
            counts = [rng.binomialvariate(trials, 0.935) for _ in range(max(budgets))]
            first = evaluate(task, 12, 12, 0.75, counts[0] / trials).return_
            for budget in budgets:
                successes = max(counts[:budget])
                point = evaluate(task, 12, 12, 0.75, successes / trials).return_
                low, _ = confidence_interval(successes, trials, max(budgets))
                lower = evaluate(task, 12, 12, 0.75, low).return_
                errors[budget].add(gain(point, baseline) - true_gain)
                selection_bias[budget].add(point - first)
                plug_in_accepts[budget] += gain(point, baseline) >= MIN_GAIN
                bound_accepts[budget] += gain(lower, baseline) >= MIN_GAIN
        for budget in budgets:
            yield {
                "trials": trials,
                "search_budget": budget,
                "draws": replicates,
                "true_gain": true_gain,
                "mean_signed_error": errors[budget].mean,
                "mean_selection_optimism": selection_bias[budget].mean,
                "selection_optimism_mcse": selection_bias[budget].standard_error,
                "plug_in_false_acceptance": plug_in_accepts[budget] / replicates,
                "bound_false_acceptance": bound_accepts[budget] / replicates,
            }


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=first.keys())
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=128)
    parser.add_argument("--optimization-replicates", type=int, default=2048)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if min(args.replicates, args.optimization_replicates) < 1:
        parser.error("Replicate counts must be positive.")
    frontiers, rates, fixed_policy = run_pilot(args.replicates)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir / "frontiers.csv", frontier_rows(frontiers, rates))
    write_rows(args.output_dir / "rate_curves.csv", rate_rows(rates))
    write_rows(args.output_dir / "fixed_policy.csv", fixed_policy_rows(fixed_policy))
    write_rows(args.output_dir / "optimization.csv", optimization_rows(args.optimization_replicates))
    manifest = {
        "python": platform.python_version(),
        "pilot_seed": PILOT_SEED,
        "pilot_replicates": args.replicates,
        "optimization_seed": OPTIMIZATION_SEED,
        "optimization_replicates": args.optimization_replicates,
        "family_error": ALPHA,
        "minimum_gain": MIN_GAIN,
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(frontiers)} frontier summaries and {len(rates)} rate-curve rows to {args.output_dir}")


if __name__ == "__main__":
    main()

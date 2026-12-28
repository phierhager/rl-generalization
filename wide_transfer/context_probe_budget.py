"""Compute coverage from repeating a fixed protected prefix under an action budget."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ProbeBudget:
    expected_matches: float
    enough_matches: float


def balanced_requirements(branches, trials_each):
    """Return matches needed for the first and last reference–alternative comparisons."""
    if type(branches) is not int or branches < 2 or type(trials_each) is not int or trials_each < 1:
        raise ValueError('provide a reference, at least one alternative, and a positive branch count')
    return (trials_each - 1) * branches + 2, trials_each * branches


def evaluate(horizon, age, frequency, budget, required_matches, *, stop_unmatched=True):
    """Use independent attempts with full-length matched episodes and fixed costs."""
    if (type(horizon) is not int or type(age) is not int or not 0 <= age < horizon - 1
            or not 0. <= frequency <= 1. or type(budget) is not int or budget < 0
            or type(required_matches) is not int or required_matches < 1 or type(stop_unmatched) is not bool):
        raise ValueError('provide a protected decision time, event frequency, and valid interaction budget')
    complete = horizon + 1
    rejected = age + 2 if stop_unmatched else complete
    expected = [0.] * (budget + 1)
    possible = required_matches <= budget // complete
    tails = [[1.] + [0.] * required_matches for _ in range(budget + 1)] if possible else None
    for remaining in range(complete, budget + 1):
        hit, miss = remaining - complete, remaining - rejected
        expected[remaining] = frequency * (1. + expected[hit]) + (1. - frequency) * expected[miss]
        if tails is not None:
            for events in range(1, required_matches + 1):
                tails[remaining][events] = frequency * tails[hit][events - 1] + (1. - frequency) * tails[miss][events]
    enough = tails[-1][-1] if tails is not None else 0.
    return ProbeBudget(expected[-1], enough)

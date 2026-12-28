"""Price restricted categorical readouts in the disclosed concurrent-fault task."""

import argparse
from fractions import Fraction
from functools import cache
from itertools import permutations, product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.evidence_priority_transfer_external_tasks import ConcurrentFaults


STATES = tuple(product((0, 1), repeat=2))
COMMANDS, WAIT = (0, 1, 2), -1
PER_CYCLE = Fraction(3, 4 * ConcurrentFaults.cycles)
COMPLETION_BONUS = Fraction(1, 4)
INITIAL = (Fraction(1, 4),) * len(STATES)


def outcome_probabilities(state, command, altered):
    left, right = state
    left_prob = Fraction(1) if left and command == 1 else Fraction(18 + 37 * right + 9 * altered, 100)
    probabilities = []
    for next_left, next_right in STATES:
        right_prob = (Fraction(1) if right and command == 0 else
                      Fraction(18 + 37 * next_left + 9 * altered, 100))
        probabilities.append((left_prob if next_left else 1 - left_prob) *
                             (right_prob if next_right else 1 - right_prob))
    assert sum(probabilities) == 1
    return probabilities


def evolve(mass, command, altered):
    next_mass = [0] * len(STATES)
    for state, weight in zip(STATES, mass, strict=True):
        if weight:
            for index, probability in enumerate(outcome_probabilities(state, command, altered)):
                next_mass[index] += weight * probability
    return tuple(next_mass)


def score_given_signals(readout, altered, alternate, allowed=None):
    labels = tuple(sorted(set(readout)))
    compatible = {label: tuple(value == label for value in readout) for label in labels}
    required = tuple(ConcurrentFaults.response(state, alternate) for state in STATES)

    @cache
    def value(remaining, mass, successful):
        if not remaining:
            return COMPLETION_BONUS * sum(successful)
        total = 0
        for label, mask in compatible.items():
            current = tuple(weight if selected else 0 for weight, selected in zip(mass, mask, strict=True))
            if not any(current):
                continue
            possible = (*COMMANDS, WAIT) if allowed is None else (allowed[label],)
            payoffs = []
            for command in possible:
                correct = tuple(target == command and selected for target, selected in zip(required, mask, strict=True))
                credit = PER_CYCLE * sum(weight for weight, passes in zip(current, correct, strict=True) if passes)
                keep = tuple(weight if passes else 0 for weight, passes in zip(successful, correct, strict=True))
                if remaining == 1:
                    future = COMPLETION_BONUS * sum(keep)
                else:
                    future = value(remaining - 1, evolve(current, command, altered), evolve(keep, command, altered))
                payoffs.append(credit + future)
            total += max(payoffs)
        return total

    return value(ConcurrentFaults.cycles, INITIAL, INITIAL)


def forward_score(readout, policy, altered, alternate):
    """Check a fixed decoder by propagating the joint number of correct repairs."""
    dist = {(state, 0): Fraction(1, 4) for state in STATES}
    labels = dict(zip(STATES, readout, strict=True))
    for _ in range(ConcurrentFaults.cycles):
        updated = {}
        for (state, successes), probability in dist.items():
            command = policy[labels[state]]
            correct = command == ConcurrentFaults.response(state, alternate)
            for later, transition in zip(STATES, outcome_probabilities(state, command, altered), strict=True):
                key = later, successes + correct
                updated[key] = updated.get(key, 0) + probability * transition
        dist = updated
    return sum(weight * (PER_CYCLE * successes + COMPLETION_BONUS * (successes == ConcurrentFaults.cycles))
               for (_, successes), weight in dist.items())


def exclusive_readout(flips):
    labels = []
    for left, right in STATES:
        raw = left, right, left | right
        signs = tuple(signal ^ flip for signal, flip in zip(raw, flips, strict=True))
        labels.append(signs.index(1) if sum(signs) == 1 else 3)
    return tuple(labels)


def best_exclusive(altered, alternate, ambiguous_commands):
    choices = []
    for flips in product((0, 1), repeat=3):
        labels = exclusive_readout(flips)
        for bind, ambiguous in product(permutations(COMMANDS), ambiguous_commands):
            commands = (*bind, ambiguous)
            value = score_given_signals(labels, altered, alternate, commands)
            assert value == forward_score(labels, commands, altered, alternate)
            choices.append((value, flips, commands))
    return max(choices)


def report():
    readouts = dict(full_joint_state=tuple(range(len(STATES))), perfect_left=tuple(left for left, _ in STATES),
                    perfect_right=tuple(right for _, right in STATES), perfect_either=tuple(l | r for l, r in STATES),
                    perfect_agreement=tuple(int(l == r) for l, r in STATES))
    for law, altered, alternate in (('stationary', False, False), ('dynamics', True, False), ('objective', False, True)):
        for name, readout in readouts.items():
            value = score_given_signals(readout, altered, alternate)
            yield dict(law=law, readout=name, mean_gain=float(value), exact_gain=str(value))
        for name, extra in (('exclusive_with_reference', (WAIT,)), ('exclusive_with_learned_other', (*COMMANDS, WAIT))):
            value, flips, commands = best_exclusive(altered, alternate, extra)
            yield dict(law=law, readout=name, mean_gain=float(value), exact_gain=str(value), polarity=flips, binding=commands)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(report()))

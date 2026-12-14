"""Count credit discovery under the registered circuit's blind nonrepeating logger."""

from collections import defaultdict
from fractions import Fraction
from math import ceil, comb

from wide_transfer.evidence_selected_external_tasks import RedundantCircuit


def material_attempt_probability(slots, connectors, minimum):
    """Integrate uniformly sampled event times and the command group's Markov chain."""
    distribution = {(0, 0, False): Fraction(1, 2), (0, 0, True): Fraction(1, 2)}
    for remaining in range(slots, 0, -1):
        updated = defaultdict(Fraction)
        for (visited, attempts, material), mass in distribution.items():
            visit = Fraction(connectors - visited, remaining)
            alternatives = ((visited, attempts, 1 - visit),
                            (visited + 1, min(minimum, attempts + material), visit))
            for next_visited, next_attempts, chance in alternatives:
                if chance:
                    updated[next_visited, next_attempts, material] += mass * chance / 3
                    updated[next_visited, next_attempts, not material] += 2 * mass * chance / 3
        distribution = updated
    if sum(distribution.values()) != 1:
        raise ValueError('the schedule and the command sequence must exhaust probability one')
    return sum(mass for (_, attempts, _), mass in distribution.items() if attempts == minimum)


def discovery_probability(task=RedundantCircuit):
    connectors = 2 * task.bays
    omitted = connectors - task.supply
    possible_slots = len(range(4, task.horizon - 8))
    eligible = material_attempt_probability(possible_slots, connectors, task.supply)
    correct_material = Fraction(1, 2 ** task.supply)
    correct_omissions = Fraction(comb(task.bays, omitted), comb(connectors, omitted))
    return eligible, eligible * correct_material * correct_omissions


def worst_law_gain_upper(credit, resets):
    """Bound gain after blind logs when the two material commands may be swapped."""
    return min(Fraction(1), Fraction(1, 2) + resets * credit)


if __name__ == '__main__':
    attempted, credit = discovery_probability()
    for label, probability in [('enough material attempts', attempted), ('positive credit in one reset', credit),
                               ('positive credit in 48 independent resets', 1 - (1 - credit) ** 48),
                               ('worst-law gain upper bound after 48 blind resets', worst_law_gain_upper(credit, 48))]:
        print(f'{label}\t{float(probability):.12g}')
    required = ceil((Fraction(4, 5) - Fraction(1, 2)) / credit)
    print(f'necessary blind resets for 80% worst-law gain\t{required}')

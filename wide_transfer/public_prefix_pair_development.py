"""Measure whether independent reset logs can substitute for coupled readout pulses."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import causal_readout_return_development as credit
from wide_transfer import command_readout_evidence_development as readout


LAWS = (readout.CONVEYOR, 'dynamics'), (readout.TRAP, 'dynamics'), (readout.FERMENTER, 'observation')
NAMESPACE = 'engineering-independent-public-prefix-pairs'


def enrolled(histories, commands, lag):
    common = defaultdict(list)
    for reset, (observations, actions, _) in enumerate(histories):
        words = tuple(map(credit.returns.unwrap, observations))
        for pivot in range(min(len(actions) - lag + 1, len(words) - lag)):
            if any(action not in commands for action in actions[pivot:pivot + lag]):
                continue
            key = words[:pivot + 1], actions[:pivot], actions[pivot + 1:pivot + lag]
            common[key].append((reset, actions[pivot], words[pivot + lag]))
    return common


def compare(case):
    (family, law), draw = case
    identity = family, law, draw
    panel = readout.FAMILIES[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    (histories, commands, _, _, _, _), charge = credit.protected_scout(panel, identity, seed)
    fitted = tuple(readout.compare(identity))
    for lag, field in zip(readout.LAGS, fitted, strict=True):
        data = enrolled(histories, commands, lag)
        clusters, same, different = 0, 0, 0
        same_equal, changed_equal, late_different, late_changed_equal = 0, 0, 0, 0
        changed_actions, supported_actions = set(), set()
        fitted_field = field['pulse_fields'] == 1
        if fitted_field:
            width, step, phase = (int(field[f'pulse_{name}']) for name in ('widths', 'divisors', 'phases'))
        for (pre_words, _, _), paths in data.items():
            clusters += len(paths) > 1
            for (_, a, left), (_, b, right) in combinations(paths, 2):
                equal = fitted_field and readout.invariant((width, step, None), left, right, phase)
                if a == b:
                    same += 1
                    same_equal += equal
                else:
                    different += 1
                    changed_equal += equal
                    if len(pre_words) >= 6:
                        late_different += 1
                        late_changed_equal += equal
                    actions = frozenset((a, b))
                    changed_actions.add(actions)
                    if equal:
                        supported_actions.add(actions)
        yield dict(family=family, law=law, draw=draw, lag=lag, protected_resets=len(histories), charge=charge,
                   fitted_field=fitted_field, repeated_prefix_clusters=clusters, placebo_pairs=same,
                   placebo_remainder_equal=same_equal, distinct_action_pairs=different,
                   distinct_action_remainder_equal=changed_equal, prefix_five_or_longer_distinct_action_pairs=late_different,
                   prefix_five_or_longer_distinct_action_remainder_equal=late_changed_equal,
                   available_action_combinations=len(changed_actions), matching_action_combinations=len(supported_actions),
                   required_action_combinations=len(commands) * (len(commands) - 1) // 2)


def evaluate(case):
    return list(compare(case))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for rows in pool.map(evaluate, product(LAWS, credit.DRAWS)) for row in rows])

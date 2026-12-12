"""Test whether stress-guided removal of individual rules retains useful recurrence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.positive_retention_development import sample
from wide_transfer.recurrent_entry_development import compare
from wide_transfer.transport_learner import CheckedTrials


PRESSURE = ((False, True), (True, False), (True, True))
SCREEN_RESETS = 8
FRESH_DRAWS = range(1840110, 1840116)


def shortlist(family, law, seed, rules):
    """Select a whole candidate and keep the stress screen out of its final audit."""
    world = source.tasks.Episodes(family, law, 0, f'rule-subset-screen:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        variants = [tuple(group) for count in range(1, len(rules) + 1) for group in combinations(rules, count)]
        rng = Random(f'subset-screen:{seed}')
        rng.shuffle(variants)
        choices, disqualified = [], 0
        for subset in variants:
            policy = DeadlineController(source.Feedback(world.interface.fallback, subset, visible=True))
            unsafe = False
            for mode, index in product(PRESSURE, range(SCREEN_RESETS)):
                world.task.resets.seed(f'subset-stress:{seed}:{mode}:{index}')
                if sample(world, checked, policy, mode) < world.baseline:
                    unsafe = True
                    break
            if unsafe:
                disqualified += 1
                continue
            values = []
            for index in range(SCREEN_RESETS):
                world.task.resets.seed(f'subset-ordinary:{seed}:{index}')
                values.append(sample(world, checked, policy, None))
            if min(values) >= world.baseline and mean(values) > world.baseline:
                choices.append((mean(values), len(subset), subset))
        chosen = max(choices)[2] if choices else ()
        return chosen, dict(screen_charge=checked.spent, variants=len(variants), rejected_at_pressure=disqualified,
                            screen_positive=len(choices))
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    rules, fit = source.learn(family, law, seed)
    subset, screen = shortlist(family, law, seed, rules)
    variants = (('capped', rules, 3), ('full', rules, None), ('stress_subset', subset, None))
    return [dict(family=family, law=law, draw=draw, arm=name, deployed_rules=len(candidate), **fit, **screen,
                 **compare(family, law, seed, candidate, source.Feedback, cap))
            for name, candidate, cap in variants]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    qualified = [family for family, spec in source.tasks.FAMILIES.items() if spec.qualified]
    work = list(product(qualified, ('dynamics', 'aliased', 'misdirected'), FRESH_DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for rows in pool.map(case, work) for row in rows]
    write_csv(args.output, outcomes)

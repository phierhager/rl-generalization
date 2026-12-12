"""Use complete trajectory agreement to screen recurrent rules with fewer protected probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import recurrent_intervention_development as source
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_entry_development import compare
from wide_transfer.recurrent_rule_subset_development import PRESSURE, shortlist
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


TRIALS = 30
MINIMUM_MATCHES = 4
DRAWS = range(1840130, 1840136)


def reuse_screen(family, law, seed, rules):
    world = source.tasks.Episodes(family, law, 0, f'reuse-subset-screen:{seed}')
    try:
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        subsets = [tuple(group) for count in range(1, len(rules) + 1) for group in combinations(rules, count)]
        if not subsets:
            return (), dict(screen_charge=0, variants=0, rejected_at_pressure=0, screen_positive=0)
        policies = [DeadlineController(source.Feedback(world.interface.fallback, subset, visible=True)) for subset in subsets]
        modes = (*PRESSURE, None)
        support = [{mode: [] for mode in modes} for _ in subsets]
        generator = Random(f'compatible-subset-assign:{seed}')
        for mode, trial in product(modes, range(TRIALS)):
            world.forced = mode
            world.set_assay_mode(None)
            selected = generator.randrange(len(policies))
            world.task.resets.seed(f'compatible-subset:{seed}:{mode}:{trial}')
            trace = protected_trial(checked, policies[selected], world.baseline, checked.spent + world.interface.horizon + 1)
            if mode is not None and (world.task.control_pressure, world.task.repair_pressure) != mode:
                raise ValueError('a trajectory supplies pressure evidence only in a verified mode')
            matching = [i for i, option in enumerate(policies) if follows(option, trace)]
            if selected not in matching:
                raise ValueError('the chosen controller must reproduce every observed action')
            weight = len(policies) / len(matching)
            for index in matching:
                support[index][mode].append((weight, world.raw))
        ranked, rejected = [], 0
        for policy, estimates in zip(subsets, support, strict=True):
            if any(raw < world.baseline for subsample in estimates.values() for _, raw in subsample):
                rejected += 1
                continue
            if min(map(len, estimates.values())) < MINIMUM_MATCHES:
                continue
            ordinary = estimates[None]
            value = sum(weight * raw for weight, raw in ordinary) / sum(weight for weight, _ in ordinary)
            if value > world.baseline:
                ranked.append((value, len(policy), policy))
        return max(ranked)[2] if ranked else (), dict(screen_charge=checked.spent, variants=len(subsets),
                                                      rejected_at_pressure=rejected, screen_positive=len(ranked))
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    seed = f'{family}:{law}:{draw}'
    rules, fit = source.learn(family, law, seed)
    rows = []
    for name, screen in (('direct', shortlist), ('trajectory_agreement', reuse_screen)):
        candidate, diagnostics = screen(family, law, seed, rules)
        evidence = compare(family, law, seed, candidate, source.Feedback, None)
        rows.append(dict(family=family, law=law, draw=draw, arm=name, rules=len(candidate),
                         **fit, **diagnostics, **evidence))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    families = [family for family, spec in source.tasks.FAMILIES.items() if spec.qualified]
    work = list(product(families, ('dynamics', 'aliased', 'misdirected'), DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outcomes = [row for rows in pool.map(case, work) for row in rows]
    write_csv(args.output, outcomes)

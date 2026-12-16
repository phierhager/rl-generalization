"""Localize a completion fault when a known trigger only sometimes causes loss."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import log, sqrt
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import completion_direction_repair_development as prior
from wide_transfer import merge_completion_development as merge
from wide_transfer import targeted_completion_pressure_development as localized
from wide_transfer import triangulation_public_structure_development as split


ARMS = 'exact_elimination', 'noisy_localization', 'exhaustive'
PROBE_REPEATS, CHANCE = 24, .20


def rank_noisy(audit):
    present, positive = Counter(), Counter()
    bad = 0
    for value, _, actions in audit:
        patterns = localized.observed_patterns(actions)
        present.update(patterns)
        if value < 0.:
            positive.update(patterns)
            bad += 1
    total = len(audit)

    def contrast(pattern):
        observed = present[pattern]
        failures = positive[pattern]
        with_pattern = (failures + .5) / (observed + 1.)
        without_pattern = (bad - failures + .5) / (total - observed + 1.)
        return with_pattern - without_pattern, failures

    return sorted(positive, key=lambda pattern: (*(-value for value in contrast(pattern)), pattern))


def identify(mode, audit, trial, forbidden, known):
    positive = [localized.observed_patterns(actions) for value, _, actions in audit if value < 0.]
    if mode == 'exact_elimination':
        _, choices = localized.unresolved(audit)
    elif mode == 'noisy_localization':
        choices = rank_noisy(audit)
    else:
        choices = tuple(product(range(3), repeat=3))
    estimated, interactions, resets = set(), 0, 0
    for pattern in choices:
        if pattern not in known:
            confirmed = False
            for repeat in range(PROBE_REPEATS):
                value, charge, _ = trial(f'probe:{pattern}:{repeat}', forbidden, pattern)
                interactions += charge
                resets += 1
                if value < 0.:
                    confirmed = True
                    break
            known[pattern] = confirmed
        if known[pattern]:
            estimated.add(pattern)
        if mode != 'exhaustive' and all(family & estimated for family in positive):
            break
    unexplained = any(not family & estimated for family in positive)
    return estimated, resets, interactions, unexplained


def case(identity):
    family, law, draw = identity
    namespace = f'disclosed-stochastic-completion:{family}:{draw}'
    rules, floor, fitted, status = prior.fit(family, namespace)
    if not rules:
        return [dict(family=family, law=law, draw=draw, mode=mode, status=status, released=False, fit_charge=fitted,
                     probes=0, probe_charge=0, first_audit_charge=0, repair_audit_charge=0, unsupported=True,
                     initial_audit_harms=0, assessment_harms=0, gain=0., repairs=0) for mode in ARMS]
    _, _, (begin, _, commands, _, _, _) = rules[0][0]
    model = prior.SplitPattern if family == 'split' else prior.MergePattern
    legend = tuple(sorted(model.actions).index(command) - 1 for command in commands)

    @lru_cache(maxsize=512)
    def program(tape, forbidden):
        return prior.execute(rules, forbidden, tape)

    def trial(purpose, forbidden, probe=None):
        seed = f'{namespace}:{purpose}'
        pressure = Random(f'{seed}:independent-force').random() < CHANCE
        choose = split.timed(begin, probe) if probe is not None else (
            lambda tape: program(tuple(tape), forbidden) if len(tape) == begin + 1 else None)
        _, applied, reward = split.run_trial(law, seed, choose, legend, process=model, pressure=(pressure, True))
        return reward - floor, len(applied), applied

    def audit(stage, forbidden):
        return [trial(f'{stage}:{index}', forbidden) for index in range(prior.AUDIT)]

    initial = audit('initial', frozenset())
    initial_harms = sum(value < 0. for value, _, _ in initial)
    first_charge = sum(charge for _, charge, _ in initial)
    assessed = []
    for mode in ARMS:
        current, forbidden, known = initial, frozenset(), {}
        probe_charge = repair_charge = probes = repairs = 0
        unsupported = False
        for index in range(localized.MAX_REPAIRS):
            if all(value >= 0. for value, _, _ in current):
                break
            estimated, count, charged, unsupported = identify(mode, current, trial, forbidden, known)
            probes += count
            probe_charge += charged
            proposed = {tuple(commands[action] for action in pattern) for pattern in estimated} - forbidden
            if unsupported or not proposed:
                unsupported = True
                break
            forbidden |= proposed
            current = audit(f'repair:{index}', forbidden)
            repairs += 1
            repair_charge += sum(charge for _, charge, _ in current)
        values = [value for value, _, _ in current]
        released = not unsupported and min(values) >= 0. and mean(values) > sqrt(log(20.) / (2 * prior.AUDIT))
        returns, oracle = [], []
        witness = split.witness if family == 'split' else merge.witness
        for i in range(prior.ASSESSMENT):
            name = f'assessment:{i}'
            returns.append(trial(name, forbidden)[0] if released else 0.)
            oracle.append(witness(law, f'{namespace}:{name}') - floor)
        assessed.append(dict(family=family, law=law, draw=draw, mode=mode, status=status,
                             released=released, fit_charge=fitted, probes=probes, probe_charge=probe_charge,
                             first_audit_charge=first_charge, repair_audit_charge=repair_charge,
                             unsupported=unsupported, initial_audit_harms=initial_harms,
                             assessment_harms=sum(value < 0. for value in returns), gain=sum(returns)/sum(oracle),
                             repairs=repairs))
    return assessed


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draws', type=int, default=24)
    parser.add_argument('--draw-base', type=int, default=443400)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    identities = product(prior.FAMILIES, localized.LAWS, range(args.draw_base, args.draw_base + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = [row for batch in pool.map(case, identities) for row in batch]
    write_csv(args.output, results)

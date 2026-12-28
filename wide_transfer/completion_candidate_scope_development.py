"""Pressure-check the action histories reachable after a completion repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import ceil, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import completion_direction_repair_development as prior
from wide_transfer import merge_completion_development as merge
from wide_transfer import stochastic_completion_pressure_development as comparison
from wide_transfer import targeted_completion_pressure_development as localization
from wide_transfer import triangulation_public_structure_development as split


WAVE_LIMIT, PREVIEW_RESETS, TAIL = 4, 24, .05
WIDTH = 3
FREQUENCY = comparison.CHANCE
DRAWS = range(443500, 443524)


def verify_scope(identity, *, grouped=False):
    family, law, draw = identity
    seed = f'disclosed-stochastic-completion:{family}:{draw}'
    rules, floor, setup, status = prior.fit(family, seed)
    arm = 'group_checked_scope' if grouped else 'checked_scope'
    if not rules:
        return dict(family=family, law=law, draw=draw, arm=arm, fit_status=status, fit_charge=setup,
                    previews=0, patterns=0, screened=0, excluded=0, probe_charge=0, preview_charge=0,
                    audit_charge=0, assessment_harms=0, executed=0, released=False, oracle_gain=0.)
    _, _, (begin, _, actions, _, _, _) = rules[0][0]
    model = prior.SplitPattern if family == 'split' else prior.MergePattern
    legend = tuple(sorted(model.actions).index(command) - 1 for command in actions)
    catalogue = frozenset(product(actions, repeat=WIDTH))
    maximum_tests = len(catalogue) * (2 if grouped else 1)
    budget = ceil(log(TAIL / maximum_tests) / log(1. - FREQUENCY))

    @lru_cache(maxsize=768)
    def program(tape, blocked):
        return prior.execute(rules, blocked, tape)

    def trial(label, policy, *, neutral=False):
        identity = f'{seed}:{label}'
        active = not neutral and Random(f'{identity}:independent-force').random() < FREQUENCY
        reading, executed, raw = split.run_trial(law, identity, policy, legend, process=model,
                                                 pressure=(active, True))
        return reading, executed, raw - floor

    tapes, preview_charge = [], 0
    for index in range(PREVIEW_RESETS):
        tape, operations, _ = trial(f'new-preview:{index}', lambda _: (), neutral=True)
        tapes.append(tape[:begin + 1])
        preview_charge += len(operations)

    allowed, blocked, checks = set(), set(), {}
    probe_charge = screened = 0

    def test_group(patterns):
        nonlocal probe_charge, screened
        programs = [tuple(actions.index(command) for command in pattern) for pattern in patterns]
        logical = tuple(command for part in programs for command in (*part, -1)) if grouped else programs[0]
        label = f'group-scope:{logical}' if grouped else f'scope:{logical}'
        detected = False
        for repeat in range(budget):
            _, applied, raw = trial(f'{label}:{repeat}', split.timed(begin, logical))
            probe_charge += len(applied)
            screened += 1
            if raw < 0.:
                detected = True
                break
        if detected and len(patterns) > 1:
            midpoint = len(patterns) // 2
            test_group(patterns[:midpoint])
            test_group(patterns[midpoint:])
        else:
            checks.update(dict.fromkeys(patterns, repeat + 1))
            (blocked if detected else allowed).update(patterns)

    batch_size = (model.horizon - 1 - begin - 6) // (WIDTH + 1) if grouped else 1
    if batch_size < 1:
        raise ValueError('the protected trial must allow a full probe and the delayed consequence')
    for _ in range(WAVE_LIMIT):
        seen = set()
        for tape in tapes:
            predicted = program(tape, frozenset(blocked))
            if predicted:
                plan = tuple(actions[index] for index in predicted)
                seen.update(localization.observed_patterns(plan, WIDTH))
        new = sorted(seen - checks.keys())
        if not new:
            break
        for offset in range(0, len(new), batch_size):
            test_group(new[offset:offset + batch_size])

    restricted = catalogue - allowed

    def policy(tape):
        return program(tuple(tape), restricted) if len(tape) == begin + 1 else None

    audit = [trial(f'checked-scope-audit:{index}', policy) for index in range(prior.AUDIT)]
    raw = [item[2] for item in audit]
    released = min(raw) >= 0. and mean(raw) > sqrt(log(20.) / (2 * prior.AUDIT))
    audit_charge = sum(len(commands) for _, commands, _ in audit)
    values, ceiling, executed = [], [], 0
    witness = split.witness if family == 'split' else merge.witness
    for index in range(prior.ASSESSMENT):
        label = f'assessment:{index}'
        if released:
            _, applied, value = trial(label, policy)
            executed += any(action >= 0 for action in applied)
        else:
            value = 0.
        values.append(value)
        ceiling.append(witness(law, f'{seed}:{label}') - floor)
    return dict(family=family, law=law, draw=draw, arm=arm, fit_status=status, fit_charge=setup,
                previews=len(tapes), patterns=len(checks), screened=screened, excluded=len(blocked),
                probe_charge=probe_charge, preview_charge=preview_charge, audit_charge=audit_charge,
                assessment_harms=sum(value < 0. for value in values), executed=executed, released=released,
                oracle_gain=sum(values)/sum(ceiling))


def compare(identity):
    candidate = verify_scope(identity)
    return [candidate, *(dict(row, arm=row['mode']) for row in comparison.case(identity)
                         if row['mode'] == 'noisy_localization')]


def compare_grouped(identity):
    return [verify_scope(identity), verify_scope(identity, grouped=True)]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=len(DRAWS))
    parser.add_argument('--draw-base', type=int, default=DRAWS.start)
    parser.add_argument('--grouped-pressure', action='store_true')
    args = parser.parse_args()
    identities = product(prior.FAMILIES, localization.LAWS, range(args.draw_base, args.draw_base + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        task = compare_grouped if args.grouped_pressure else compare
        records = [row for paired in pool.map(task, identities) for row in paired]
    write_csv(args.output, records)

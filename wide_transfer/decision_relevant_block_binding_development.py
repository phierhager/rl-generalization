"""Compare finding an entire recoding with identifying profitable archived decisions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib import import_module
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from confirmatory.study import write_csv
from wide_transfer import irreversible_directional_bank_development as previous


DRAWS = range(2310210, 2310234)
BUDGETS = 8, 16, 32, 64
GRADE_MIN = .984
TOLERANCE = 1. - GRADE_MIN + 1e-12
ARMS = 'uniform', 'identify_labels', 'identify_decisions'
LAWS = 'recoding', 'objective_edit', 'best_program_reversal'


def supported_permutations(edges):
    """Keep the edges that participate in at least one coherent one-to-one binding."""
    rows, binding = linear_sum_assignment(~edges)
    if not np.all(edges[rows, binding]):
        return None
    by_source = np.zeros_like(edges)
    by_source[binding] = edges
    _, components = connected_components(csr_matrix(by_source), directed=True, connection='strong')
    return edges & (components[binding, None] == components[None, :])


def compare_queries(available, gains, arm, random):
    probes = list(range(1, gains.shape[1]))
    random.shuffle(probes)
    if arm == 'uniform':
        return probes[0]
    values = gains[available]
    target = np.max(values, axis=1, keepdims=True) - values

    def score(program):
        contrasts = values[:, program]
        distinguishable = np.abs(contrasts[:, None] - (.5 + .5*GRADE_MIN)*contrasts[None, :]) <= TOLERANCE
        candidates = [target[consistent] for consistent in distinguishable.T]
        label_error = sum(len(posterior) for posterior in candidates)
        decision_error = sum(float(np.max(posterior, axis=0).min()) for posterior in candidates)
        return ((decision_error, label_error) if arm == 'identify_decisions' else (label_error,))

    return min(probes, key=score)


def lower_bound_and_policy(edges, archived):
    supported_gains = np.minimum(archived, GRADE_MIN*archived)
    lower = np.where(edges[:, :, None], supported_gains, np.inf).min(axis=1)
    candidate = lower.argmax(axis=1)
    chosen = supported_gains[:, candidate].T
    rows, cols = linear_sum_assignment(np.where(edges, chosen, np.inf))
    return float(chosen[rows, cols].mean()), candidate


def payoff_table(task, programs, law):
    return np.asarray([[task.payouts(profile, law)[program] for program in programs]
                       for profile in range(task.profile_count)])


def simulate(item, panels):
    family, draw = item
    task = import_module(panels[family]).TASKS[family]
    programs = previous.model.credit.PROGRAMS
    old = payoff_table(task, programs, 'stationary')
    bank = previous.model.choose_bank(old)
    source = old[:, bank]
    archive = source - source[:, :1]
    objective = payoff_table(task, [programs[index] for index in bank], 'objective')
    changed = archive.copy()
    best = changed.argmax(axis=1)
    affected = np.flatnonzero(best != 0)
    changed[affected, best[affected]] = -.20
    seed = f'engineering-decision-relevant-block-binding:{family}:{draw}'
    random = Random(seed)
    count = len(source)
    real_binding = np.asarray(random.sample(range(count), count))
    visits = [random.randrange(count) for _ in range(BUDGETS[-1])]
    grades = [random.uniform(GRADE_MIN, 1.) for _ in visits]
    rows = []
    for case, payoff in zip(LAWS, (archive, objective - objective[:, :1], changed), strict=True):
        observed = payoff[real_binding]
        oracle = float(np.max(observed, axis=1).mean())
        for arm in ARMS:
            tie_break = Random(f'{seed}:probe-choice')
            possible = np.ones((count, count), dtype=bool)
            contradicted = None
            for sequence, (arrival, quality) in enumerate(zip(visits, grades, strict=True), 1):
                if possible is not None:
                    program = compare_queries(possible[arrival], archive, arm, tie_break)
                    reading = quality*observed[arrival, program]
                    possible[arrival] &= np.abs(archive[:, program] - reading) <= TOLERANCE
                    possible = supported_permutations(possible)
                    if possible is None:
                        contradicted = sequence
                    elif case == 'recoding' and not possible[np.arange(count), real_binding].all():
                        raise ValueError('every checked probe must retain the actual ordinary binding')
                if sequence not in BUDGETS:
                    continue
                bound, selected = (lower_bound_and_policy(possible, archive) if possible is not None
                                   else (0., np.zeros(count, dtype=int)))
                release = bound > 1e-12
                implemented = float(observed[np.arange(count), selected].mean()) if release else 0.
                if case == 'recoding' and implemented + 1e-12 < bound:
                    raise ValueError('the true ordinary gain must satisfy the conditional archive bound')
                rows.append(dict(family=family, draw=draw, law=case, arm=arm, probes=sequence,
                                 total_interactions=2*(task.horizon + 1)*sequence,
                                 contradicted_at=contradicted,
                                 unresolved_edges=int(possible.sum()) if possible is not None else 0,
                                 identified_labels=int((possible.sum(axis=1) == 1).sum()) if possible is not None else 0,
                                 changed_decisions=int(np.count_nonzero(selected)) if release else 0,
                                 lower_gain=bound, release=release, realized=implemented, bank_oracle=oracle,
                                 harmful=implemented < -1e-12))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    panels = {name: previous.model.credit.panel.__name__ for name, _ in previous.model.credit.order.CASES}
    panels.update({name: previous.additional.__name__ for name, _ in previous.ADDITIONAL_CASES})
    cases = product(panels, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(simulate, panels=panels), cases) for row in group])

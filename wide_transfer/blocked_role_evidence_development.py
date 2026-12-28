"""Check whether balanced coherent assignments improve terminal role credit."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer import disclosed_role_conditioned_credit as credit
from wide_transfer import disclosed_role_scope_expansion as expansion
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-blocked-role-credit'
RESERVED, DRAWS = 2328799, range(2328800, 2328816)
BUDGETS = 16, 32
COHERENT, BLOCKED, CROSSED = ARMS = 'coherent', 'blocked_keys', 'crossed_opening_response'
earlier, later = roles.earlier, roles.external
CASES = (
    *((panel.__name__, family, law) for panel, family, laws in (
        (later, later.tasks.LAMINATE, ('stationary', 'objective')),
        (later, later.tasks.NATIVE, ('stationary', 'actions', 'aliased')),
        (earlier, earlier.tasks.NATIVE, ('stationary', 'actions')),
        (earlier, earlier.tasks.CORRELATION, ('observation',)),
    ) for law in laws),
)


class Balanced(expansion.OrdinalLogger):
    def __init__(self, roles, commands, fallback, seed, *, crossed):
        super().__init__(roles, commands, fallback, seed, True)
        self.seed, self.crossed, self.episode = seed, crossed, -1

    def start(self, observation):
        self.episode += 1
        return super().start(observation)

    def random_assignment(self, key):
        size = len(self.commands)
        if self.crossed:
            block, within = divmod(self.episode, size ** 2)
            opening, response = divmod(within, size)
            slot = opening if key[0] == 'opening' else response
        else:
            block, slot = divmod(self.episode, size)
        permutation = Random(f'{self.seed}:{block}:{key}').sample(self.commands, size)
        return permutation[slot]


class Constant(credit.Actor):
    def acquire(self, _head):
        return KEEP

    def respond(self, _head, _previous, _word, _opening):
        return KEEP


def decision_evidence(model, logged, candidate, reference):
    histories = list(logged) + candidate + reference
    blocks = [credit.blocks(row, model) for row in histories]
    sizes = len(logged), len(candidate), len(reference)
    complete = max(map(len, blocks[:sizes[0]]))
    if not complete:
        return dict(design_rank=0, missing_direction=None, predicted_lift=None, actual_lift=None)
    features = [model.counts(trace) for trace in blocks]
    names = sorted({key for row in features for key in row})
    matrix = np.asarray([[row[key] / complete for key in names] for row in features])
    fit, tested, baseline = np.split(matrix, (sizes[0], sizes[0] + sizes[1]))
    design = fit - fit.mean(axis=0)
    _, singular, basis = np.linalg.svd(design, full_matrices=False)
    rank = int(sum(singular > singular[0] * max(design.shape) * np.finfo(float).eps))
    basis = basis[:rank]
    direction = tested.mean(axis=0) - baseline.mean(axis=0)
    residual = direction - (direction @ basis.T) @ basis
    norm = np.linalg.norm(direction)
    weights = np.asarray([model.weights.get(name, 0.) for name in names]) if model.fitted else np.zeros(len(names))
    return dict(design_rank=rank, missing_direction=float(np.linalg.norm(residual) / norm) if norm else 0.,
                predicted_lift=float(direction @ weights), actual_lift=mean(row[-1] for row in candidate)
                - mean(row[-1] for row in reference))


def measure(identity):
    (source, family, law), draw = identity
    panel = roles.DESIGNS[source]
    public = SimpleNamespace(Episodes=panel.Episodes, ceiling=lambda *_: 1.)
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'

    def collect(stage, count, make):
        rows, commands, charged, failed = credit.evidence.gather(public, family, law, f'{seed}:{stage}', count, make)
        if failed or len(rows) != count:
            raise ValueError('blocked learning requires complete protected assignments')
        return rows, commands, charged

    scout, commands, charge = collect('scout', 2 * roles.FOLD, lambda allowed, fallback: credit.evidence.Uniform(
        allowed, fallback, f'{seed}:random'))
    words = list(map(expansion.observations, scout))
    layout = roles.infer(words[:roles.FOLD])
    discovered = bool(layout and KEEP in commands and roles.check(words[roles.FOLD:], layout)['passed'])
    common = dict(family=family, law=law, draw=draw, scout_charge=charge, discovered=discovered)
    if not discovered:
        return [dict(common, arm=arm, fit_resets=count, gain=0.) for arm, count in product(ARMS, BUDGETS)]

    def logger(arm, allowed, fallback):
        if arm == COHERENT:
            return expansion.OrdinalLogger(layout, allowed, fallback, f'{seed}:assign', True)
        return Balanced(layout, allowed, fallback, f'{seed}:assign', crossed=arm == CROSSED)

    output = []
    for arm in ARMS:
        data, available, fit_charge = collect('assignment', BUDGETS[-1], lambda c, b: logger(arm, c, b))
        if available != commands or sum(len(row[1]) + 1 for row in data) != fit_charge:
            raise ValueError('the billed fitting receipts and command menu must agree')
        for count in BUDGETS:
            records = data[:count]
            expanded, added, conflicts, checked = expansion.expand(layout, records)
            fitted = None

            def candidate(allowed, fallback):
                nonlocal fitted
                fitted = credit.Credit(expanded, allowed, fallback, records, remembered=True)
                return fitted

            selected, _, assessed = collect('assessment', credit.ASSESS, candidate)
            constant, _, baseline = collect('assessment', credit.ASSESS, lambda _, fallback: Constant(expanded, fallback))
            floor = panel.FAMILIES[family].baseline
            scale = (1. - floor) / (panel.ceiling(family, law) - floor)
            observed = Counter((opening, word, command) for row in records
                               for _, _, word, opening, command in credit.blocks(row, fitted))
            output.append(dict(common, **decision_evidence(fitted, records, selected, constant), arm=arm,
                               fit_resets=count, gain=scale * mean(row[-1] for row in selected), checked=checked,
                               added=added, conflicts=conflicts, supported_pairs=sum(tally >= 2 for tally in observed.values()),
                               fit_charge=sum(len(row[1]) + 1 for row in records), assessment_charge=assessed + baseline))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = product(CASES, (RESERVED,) if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(measure, identities) for row in group])

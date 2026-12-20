"""Compare choosing a binding with testing the complete policy it implies."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from confirmatory.study import write_csv
from wide_transfer.cribbage_reply_identification import GRADES, LOT_COUNT, REPLY_MAPS, payoff_table
from wide_transfer.live_selective_serial_recovery_external_tasks import PublicCribbage


SEED, HISTORIES, RESETS = 2341912, 512, 6
ACTIVE_LOTS = 4, LOT_COUNT
STRESS = ('independent_lot_mixture', 'midcourse_edit', 'independent_reset_mixture')
STRATEGIES = ('uniform', 'archive', 'separate_bindings', 'separate_then_check', 'separate_gain_80', 'separate_gain_90')
FIRST, SECOND = map(np.asarray, zip(*combinations(range(len(REPLY_MAPS)), 2)))
MASK = 1 << np.arange(len(REPLY_MAPS))
EPSILON = 1.e-8


def program_payoffs():
    table = payoff_table()
    return np.stack([table[:, :, binding].reshape(len(table), -1) for binding in REPLY_MAPS], axis=2)


def compatible_policies(payoffs):
    packets, commands, bindings = payoffs.shape
    expected_mixture = .5 * (payoffs[:, :, 0] + payoffs[:, :, -1])
    normalized = sparse.hstack((sparse.kron(sparse.identity(packets), np.ones((1, commands))),
                               sparse.csr_matrix((packets, 1))), format='csr')
    obj = np.r_[np.zeros(packets * commands), -1.]
    gain, blend = np.zeros(1 << bindings), np.zeros(1 << bindings)
    for subset in range(1, len(gain)):
        laws = np.flatnonzero(subset & MASK)
        constraints = -payoffs[:, :, laws].reshape(-1, len(laws)).T / packets
        compatible = sparse.csr_matrix(np.c_[constraints, np.ones(len(laws))])
        result = linprog(obj, A_ub=compatible, b_ub=np.zeros(len(laws)), A_eq=normalized,
                         b_eq=np.ones(packets), bounds=(0., 1.), method='highs')
        if not result.success or max(compatible @ result.x) > EPSILON:
            raise ValueError('the robust program must attain its claimed gain in every retained law')
        y, z = result.ineqlin.marginals, result.eqlin.marginals
        residual = obj - compatible.T @ y - normalized.T @ z
        if abs(result.fun - z.sum() - np.minimum(0., residual).sum()) > EPSILON:
            raise ValueError('the robust program must attain the compatible gain dual')
        gain[subset] = result.x[-1]
        blend[subset] = expected_mixture.ravel() @ result.x[:-1] / packets
    return gain, blend, expected_mixture.max(axis=1).mean()


def required_groups(gain, target):
    groups = []
    for subset in range(1, len(gain)):
        members = (subset & MASK) != 0
        if gain[subset] < target and all(gain[subset ^ bit] >= target for bit in MASK[members]):
            groups.append((members, members[FIRST] & members[SECOND]))
    return groups


def separating_choices(totals, options, compatible, groups):
    potential = totals[:, None, :] + options
    first, second = potential[..., FIRST], potential[..., SECOND]
    clearance = GRADES[0] * np.maximum(first, second) - np.minimum(first, second)
    if groups is None:
        relevant = compatible[:, FIRST] & compatible[:, SECOND]
    else:
        relevant = np.stack([compatible[:, members].all(axis=1) for members, _ in groups], axis=1)
        clearance = np.stack([clearance[..., pairs].max(axis=2) for _, pairs in groups], axis=2)
    ordered = np.sort(np.where(relevant[:, None, :], clearance, np.inf), axis=2)
    return np.lexsort(ordered.transpose(2, 0, 1)[::-1], axis=-1)[:, -1]


def query(payoffs, packets, random_choices, grades, replies, method, groups, active):
    compatible = np.ones((len(packets), payoffs.shape[2]), dtype=bool)
    indices = np.arange(len(packets))
    for reset in range(packets.shape[1]):
        check_archive = method == 'archive' or (method == 'separate_then_check' and reset > 0)
        if check_archive:
            first_remaining = compatible.argmax(axis=1)
            archive = payoffs[packets[:, reset], :, first_remaining[:, None]].argmax(axis=2)
        totals, observed = np.zeros_like(compatible, dtype=float), np.zeros(len(packets))
        for lot in range(active):
            options = payoffs[packets[:, reset, lot]]
            if check_archive:
                actions = archive[:, lot]
            elif method == 'uniform':
                actions = random_choices[:, reset, lot]
            else:
                actions = separating_choices(totals, options, compatible, groups)
            predicted = options[indices, actions]
            totals += predicted
            observed += grades[:, reset, lot] * predicted[indices, replies[:, reset, lot]]
        compatible &= ((GRADES[0] * totals - EPSILON <= observed[:, None])
                       & (observed[:, None] <= totals + EPSILON))
        yield compatible.copy()


def calculate():
    payoffs = program_payoffs()
    gain, blended_gain, blended_oracle = compatible_policies(payoffs)
    packets, choices, bindings = payoffs.shape
    rng = np.random.default_rng(SEED)
    shape = HISTORIES, RESETS, LOT_COUNT
    contexts = rng.integers(packets, size=shape)
    random_choices = rng.integers(choices, size=shape)
    grades = rng.uniform(*GRADES, size=shape)
    cases = [(f'binding_{binding}', np.full(shape, binding)) for binding in range(bindings)]
    mixtures = (rng.integers(2, size=shape), np.arange(LOT_COUNT) >= LOT_COUNT // 2,
                rng.integers(2, size=(HISTORIES, RESETS, 1)))
    cases.extend((name, np.broadcast_to(weights * (bindings - 1), shape))
                 for name, weights in zip(STRESS, mixtures, strict=True))
    groups = {f'separate_gain_{target}': required_groups(gain, target / 100) for target in (80, 90)}
    for target, required in groups.items():
        if not required or any(members.sum() < 2 for members, _ in required):
            raise ValueError(f'{target} needs a nontrivial joint compatibility comparison')
    for case, replies in cases:
        for method in STRATEGIES:
            for active in ACTIVE_LOTS:
                observations = query(payoffs, contexts, random_choices, grades, replies, method, groups.get(method), active)
                for resets, compatible in enumerate(observations, 1):
                    count = compatible.sum(axis=1)
                    subsets = compatible @ MASK
                    claim = gain[subsets]
                    high = claim >= .90 - EPSILON
                    nominal_gain = blended_gain[subsets] / (1. if case == 'midcourse_edit' else blended_oracle)
                    if case not in STRESS and not compatible[:, replies[0, 0, 0]].all():
                        raise ValueError('bounded grades cannot falsify a fixed supported binding')
                    yield dict(case=case, method=method, resets=resets, active_lots=active,
                               charge=resets * (PublicCribbage.horizon + 1), histories=HISTORIES,
                               empty=int((count == 0).sum()), distinct=int((count == 1).sum()),
                               claimed_80=int((claim >= .80 - EPSILON).sum()), claimed_90=int(high.sum()),
                               missed_90=int((high & (nominal_gain < .90 - EPSILON)).sum()) if case in STRESS else 0,
                               mean_compatible=float(claim.mean()), draw=SEED)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    write_csv(cli.parse_args().output, list(calculate()))

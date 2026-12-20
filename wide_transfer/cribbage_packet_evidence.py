"""Find the payoff directions that complete native pegging returns can identify."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from confirmatory.study import write_csv
from wide_transfer.live_selective_serial_recovery_external_tasks import PublicCribbage, native_merits


PACKETS, PAIRS = 192, 9
TRAINING, REVIEW = 48, (4, 16, 32)
DRAWS = range(2340000, 2340016)


def logged_rows(packets, pairs, grades):
    if packets.shape != pairs.shape or packets.shape != grades.shape:
        raise ValueError('require a complete command pair and grade for each logged lot')
    episodes, lots = packets.shape
    return csr_matrix((grades.ravel() / lots, (np.repeat(np.arange(episodes), lots),
                                             (PAIRS * packets + pairs).ravel())),
                      shape=(episodes, PACKETS * PAIRS))


def identified_gain(matrix, known, objective):
    observed = matrix @ known
    fit = linprog(objective, A_eq=matrix, b_eq=observed, bounds=(0., 1.), method='highs')
    if not fit.success:
        raise ValueError(f'the supplied alternative payoff table is infeasible: {fit.message}')
    residual = objective - matrix.T @ fit.eqlin.marginals
    lower = float(observed @ fit.eqlin.marginals + np.minimum(0., residual).sum())
    error = max(abs(matrix @ fit.x - observed), default=0.)
    if (error > 1.e-8 or abs(lower - fit.fun) > 1.e-8 or min(fit.x) < -1.e-8 or max(fit.x) > 1. + 1.e-8):
        raise ValueError('the compatible table must attain the certified lower gain bound')
    seen = np.asarray(matrix.getnnz(axis=0)) > 0
    return dict(lower=max(0., lower), labeled_lower=float(objective @ (known * seen)), residual=float(error),
                observed_choices=int(seen.sum()), observed_witness=int(np.count_nonzero(seen & (objective > 0.))))


def calculate():
    true_table = np.array([native_merits(packet, 'actions') for packet in range(PACKETS)])
    witness = true_table.argmax(axis=1)
    objective = np.zeros_like(true_table)
    objective[np.arange(PACKETS), witness] = 1. / PACKETS
    if abs(float(objective.ravel() @ true_table.ravel()) - 1.) > 1.e-12:
        raise ValueError('the known witness must earn unit mean credit before the common grade scaling')
    for draw in DRAWS:
        rng = np.random.default_rng(draw)
        scale = TRAINING + max(REVIEW), PublicCribbage.lots
        packets = rng.integers(PACKETS, size=scale)
        grades = rng.uniform(.985, 1., size=scale)
        random = rng.integers(PAIRS, size=scale)
        fixed_pair = rng.integers(PAIRS, size=(scale[0], 1))
        whole = np.repeat(fixed_pair, scale[1], axis=1)
        assignment = {'independent': random, 'episode_pair': whole, 'witness': witness[packets]}
        for added in (0, *REVIEW):
            total = TRAINING + added
            arms = assignment.items() if added else (('training', random),)
            for design, choices in arms:
                selected = np.r_[random[:TRAINING], choices[TRAINING:total]]
                matrix = logged_rows(packets[:total], selected, grades[:total])
                bounds = identified_gain(matrix, true_table.ravel(), objective.ravel())
                yield dict(draw=draw, logger=design, added=added, episodes=total,
                           interactions=total * (PublicCribbage.horizon + 1),
                           observed_packets=len(np.unique(packets[:total])), **bounds)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(calculate()))

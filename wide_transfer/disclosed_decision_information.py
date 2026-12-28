"""Compare complete-policy queries chosen for law information or a near-oracle decision."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from scipy.special import xlogy

from confirmatory.study import write_csv
from wide_transfer import disclosed_witness_law_partition as bank


CRITERIA = 'rotate', 'law_information', 'decision_information'
CUTS = (.025, .15, .35, .55, .75, .90, .965)
FIT, CHECK = 2326000, 2326001
TARGET, NOMINAL_RELEASE = .80, .95
MAX_QUERIES = 6
LAWS = bank.LAWS
MIXTURES = {'resampled_stationary_dynamics': ('stationary', 'dynamics'),
            'resampled_stationary_objective': ('stationary', 'objective')}
NAMESPACE = 'disclosed-decision-information'


def frequencies(record):
    return np.bincount(np.searchsorted(CUTS, record), minlength=len(CUTS) + 1)


class QueryModel:
    """Use the fitted payout table as a proposal model for which evidence to buy."""

    def __init__(self, fitted):
        counts = np.asarray([[frequencies(runs) for runs in options] for options in fitted], dtype=float) + .5
        self.likelihood = counts / counts.sum(axis=-1, keepdims=True)
        self.gain = fitted.mean(axis=-1)
        self.high = (self.gain >= TARGET).astype(float)

    def release(self, belief):
        success, gain = belief @ self.high, belief @ self.gain
        selected = max(range(len(LAWS)), key=lambda action: (round(success[action], 12), gain[action], -action))
        return selected, float(success[selected])

    def next_query(self, belief, strategy):
        joint = belief[:, None, None] * self.likelihood
        marginal = joint.sum(axis=0)
        posteriors = joint / marginal[None, :, :]
        conditional_entropy = -(xlogy(joint, posteriors)).sum(axis=(0, 2))
        if strategy == 'law_information':
            return int(np.argmin(conditional_entropy))
        outcomes = np.einsum('law,lp->awp', joint, self.high)
        decision_score = outcomes.max(axis=-1).sum(axis=-1)
        return max(range(len(LAWS)), key=lambda action: (round(decision_score[action], 12),
                                                         -conditional_entropy[action], -action))

    def posterior(self, belief, action, report):
        unscaled = belief * self.likelihood[:, action, report]
        return unscaled / unscaled.sum()


def evaluate(model, test, values, charges, strategy):
    """Integrate all reachable report trees against independent empirical test distributions."""
    metrics = np.zeros((MAX_QUERIES + 1, 7))
    high = values >= TARGET

    def step(depth, belief, mass, rotate, spent):
        candidate, confidence = model.release(belief)
        accepted = confidence >= NOMINAL_RELEASE
        metrics[depth] += mass * np.asarray((1., values[candidate], high[candidate], accepted, accepted * values[candidate],
                                             accepted and not high[candidate], spent))
        if depth >= MAX_QUERIES:
            return
        action = (depth + rotate) % len(LAWS) if strategy == 'rotate' else model.next_query(belief, strategy)
        for report in np.flatnonzero(test[action]):
            step(depth + 1, model.posterior(belief, action, report), mass * test[action, report], rotate,
                 spent + charges[action])

    starts = range(len(LAWS)) if strategy == 'rotate' else range(1)
    for start in starts:
        step(0, np.full(len(LAWS), 1. / len(LAWS)), 1. / len(starts), start, 0.)
    if not np.allclose(metrics[:, 0], 1., atol=1.e-10, rtol=0.):
        raise ValueError('the unseen response trees must preserve unit probability mass at each budget')
    return metrics[:, 1:]


def summarize(family, records):
    fitted, checked = np.asarray([[[records[family, law, witness, cohort][0] for witness in LAWS] for law in LAWS]
                                  for cohort in (FIT, CHECK)])
    model = QueryModel(fitted)
    frequencies_by_law = np.asarray([[frequencies(runs) / len(runs) for runs in options] for options in checked])
    actual_gain = checked.mean(axis=-1)
    charges = np.asarray([[records[family, law, witness, CHECK][1] / bank.RESETS for witness in LAWS] for law in LAWS])
    names = (*LAWS, *MIXTURES)
    for law, strategy in product(names, CRITERIA):
        indices = tuple(LAWS.index(name) for name in MIXTURES.get(law, (law,)))
        test_dist = frequencies_by_law[list(indices)].mean(axis=0)
        values = actual_gain[list(indices)].mean(axis=0)
        cost = charges[list(indices)].mean(axis=0)
        for count, metrics in enumerate(evaluate(model, test_dist, values, cost, strategy)):
            gain, reached, accepted, released_gain, false_confidence, spent = (float(v) for v in metrics)
            yield dict(family=family, law=law, criterion=strategy, queries=count,
                       reserved_interactions=count * (bank.design.FAMILIES[family].horizon + 1),
                       mean_interactions=spent,
                       selected_gain=gain, selected_near_oracle=reached, nominal_release=accepted,
                       released_gain=released_gain, false_confidence=false_confidence, best_bank_gain=float(max(values)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    identities = product(bank.design.NOMINATIONS, LAWS, LAWS, (FIT, CHECK))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        observations = dict(pool.map(partial(bank.assess, namespace=NAMESPACE), identities))
    write_csv(args.output, [record for family in bank.design.NOMINATIONS for record in summarize(family, observations)])

"""Check a supplied candidate against calibrated law evidence and independent fresh return evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from hashlib import sha256
from itertools import combinations, product
from math import log
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import write_csv
from online_split_audit import BET_FRACTIONS, lower_mean
from wide_transfer import disclosed_decision_information as query
from wide_transfer import disclosed_witness_law_partition as bank
from wide_transfer.study import upper_binomial


NAMESPACE = 'disclosed-fixed-law-falsification'
FIT, CHECK = 2326100, 2326101
PATHS, PROBES = 4096, 6
CONFIRM = 0, 2, 4, 8, 12, 20, 32
LAWS, TARGET = query.LAWS, query.TARGET
CALIBRATION_ERROR, LAW_ERROR, GAIN_ERROR = .015, .015, .020


class CalibratedBank(query.QueryModel):
    def __init__(self, returns):
        super().__init__(returns)
        bins = len(query.CUTS) + 1
        tail = CALIBRATION_ERROR / (len(bank.design.NOMINATIONS) * len(LAWS) ** 2 * (bins + 1))
        counts = np.asarray([[query.frequencies(values) for values in options] for options in returns])
        uppers = {int(count): upper_binomial(int(count), bank.RESETS, tail) for count in np.unique(counts)}
        self.log_upper = np.log(np.asarray([uppers[int(count)] for count in counts.flat]).reshape(counts.shape))
        self.gain_lower = np.asarray([[lower_mean(values, tail) for values in options] for options in returns])
        alternatives = [*self.likelihood, *((self.likelihood[a] + self.likelihood[b]) / 2
                                             for a, b in combinations(range(len(LAWS)), 2))]
        self.log_alternatives = np.log(np.asarray(alternatives))
        self.log_likelihood = np.log(self.likelihood)

    @lru_cache(maxsize=16384)
    def planned_query(self, belief):
        return self.next_query(np.asarray(belief), 'law_information')

    @lru_cache(maxsize=16384)
    def planned_release(self, belief):
        return self.release(np.asarray(belief))[0]


class Evidence:
    def __init__(self, model):
        laws, alternatives = len(LAWS), len(model.log_alternatives)
        self.model = model
        self.likelihood = np.zeros((PATHS, laws))
        self.upper = np.zeros((PATHS, laws))
        self.alternatives = np.zeros((PATHS, alternatives))
        self.removed = np.zeros((PATHS, laws), dtype=bool)
        self.payoff = np.zeros((PATHS, len(BET_FRACTIONS)))
        self.direct = np.zeros(PATHS, dtype=bool)

    def update(self, actions, values, *, confirming):
        observed = np.searchsorted(query.CUTS, values)
        self.likelihood += self.model.log_likelihood[:, actions, observed].T
        self.upper += self.model.log_upper[:, actions, observed].T
        self.alternatives += self.model.log_alternatives[:, actions, observed].T
        numerator = logsumexp(self.alternatives, axis=1) - log(self.alternatives.shape[1])
        self.removed |= numerator[:, None] - self.upper >= -log(LAW_ERROR)
        if confirming:
            self.payoff += np.log(1. + BET_FRACTIONS * (values[:, None] / TARGET - 1.))
            self.direct |= logsumexp(self.payoff, axis=1) - log(len(BET_FRACTIONS)) >= -log(GAIN_ERROR)

    def belief(self):
        return np.exp(self.likelihood - logsumexp(self.likelihood, axis=1)[:, None])

    def decisions(self, options):
        confident = np.sum(self.belief() * self.model.high[:, options].T, axis=1) >= query.NOMINAL_RELEASE
        empty = self.removed.all(axis=1)
        good = self.model.gain_lower[:, options].T >= TARGET
        from_laws = np.all(self.removed | good, axis=1) & ~empty
        return dict(nominal=confident, calibrated_laws=from_laws, independent_gain=self.direct, falsified=empty)


def evaluate(family, law, weights, model, assessment):
    seed = int.from_bytes(sha256(f'{NAMESPACE}:{family}:{law}'.encode()).digest()[:8], 'big')
    rng = np.random.default_rng(seed)
    assignment = rng.choice(len(LAWS), size=(PROBES + CONFIRM[-1], PATHS), p=weights)
    samples = rng.integers(bank.RESETS, size=assignment.shape)
    values = weights @ assessment.mean(axis=-1)
    evidence = Evidence(model)

    def explore(rounds, options, confirming):
        evidence.update(options, assessment[assignment[rounds], options, samples[rounds]], confirming=confirming)

    for rounds in range(PROBES):
        options = np.fromiter((model.planned_query(tuple(row)) for row in evidence.belief()), dtype=int, count=PATHS)
        explore(rounds, options, False)
    options = np.fromiter((model.planned_release(tuple(row)) for row in evidence.belief()), dtype=int, count=PATHS)
    outcome, known = values[options], law in LAWS
    for count in range(CONFIRM[-1] + 1):
        if count:
            explore(PROBES + count - 1, options, True)
        if count not in CONFIRM:
            continue
        decisions = evidence.decisions(options)
        decisions['union_with_direct'] = decisions['calibrated_laws'] | decisions['independent_gain']
        for method, released in decisions.items():
            if method == 'falsified':
                continue
            yield dict(family=family, law=law, method=method, queries=PROBES, confirmation=count, paths=PATHS,
                       no_compatible_law=float(decisions['falsified'].mean()),
                       true_law_excluded=float(evidence.removed[:, LAWS.index(law)].mean()) if known else None,
                       released=float(released.mean()), high_gain_release=float((released & (outcome >= TARGET)).mean()),
                       low_gain_release=float((released & (outcome < TARGET)).mean()),
                       released_gain=float(np.mean(released * outcome)), best_gain=float(np.max(values)),
                       reserved_interactions=(PROBES + count) * (bank.design.FAMILIES[family].horizon + 1))


def analyze(family, records):
    fitted, assessment = np.asarray([[[records[family, law, witness, cohort][0] for witness in LAWS] for law in LAWS]
                                    for cohort in (FIT, CHECK)])
    model = CalibratedBank(fitted)
    for law in (*LAWS, *query.MIXTURES):
        compatible = query.MIXTURES.get(law, (law,))
        weights = np.asarray([float(name in compatible) / len(compatible) for name in LAWS])
        yield from evaluate(family, law, weights, model, assessment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    identities = product(bank.design.NOMINATIONS, LAWS, LAWS, (FIT, CHECK))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = dict(pool.map(partial(bank.assess, namespace=NAMESPACE), identities))
    write_csv(args.output, [row for family in bank.design.NOMINATIONS for row in analyze(family, records)])

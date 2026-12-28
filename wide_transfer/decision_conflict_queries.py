"""Compare query allocation for law identification and joint gain certificates."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from itertools import product
from math import log
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import logsumexp, xlogy

from confirmatory.study import write_csv
from wide_transfer import disclosed_decision_information as query
from wide_transfer import disclosed_fixed_law_falsification as safety
from wide_transfer import disclosed_witness_law_partition as bank


FIT, TEST = 2342424, 2342425
NAMESPACE, PATHS, LIMIT = 'decision-conflict-query-engineering', 1024, 12
MASK = 1 << np.arange(len(bank.LAWS))
CHECKPOINTS = 0, 2, 4, 6, 8, 12
METHODS = 'parameter_information', 'decision_conflicts', 'repeat_best_worst'


class ComparedBank(safety.CalibratedBank):
    def __init__(self, data):
        super().__init__(data)
        plans, guarantees = [np.zeros(len(bank.LAWS))], [0.]
        for subset in range(1, 1 << len(bank.LAWS)):
            weights, bound = bank.mixture(self.gain_lower[(subset & MASK) != 0])
            plans.append(weights)
            guarantees.append(bound)
        self.plans, self.guarantees = np.asarray(plans), np.asarray(guarantees)
        self.conflicts = [(subset & MASK) != 0 for subset in range(1, len(guarantees))
                          if guarantees[subset] < query.TARGET
                          and all(guarantees[subset ^ bit] >= query.TARGET for bit in MASK if subset & bit)]
        self.alternative_reports = np.exp(self.log_alternatives).reshape(len(self.log_alternatives), -1)

    def choices(self, evidence, method):
        if method == 'repeat_best_worst':
            worst = np.where(evidence.removed[:, :, None], np.inf, self.gain_lower[None]).min(axis=1)
            return worst.argmax(axis=1)
        joint = evidence.belief()[:, :, None, None] * self.likelihood[None]
        posterior = joint / joint.sum(axis=1, keepdims=True)
        entropy = -xlogy(joint, posterior).sum(axis=(1, 3))
        if method == 'parameter_information':
            return entropy.argmin(axis=1)

        log_total = logsumexp(evidence.alternatives, axis=1)
        mixture_weights = np.exp(evidence.alternatives - log_total[:, None])
        report_probs = (mixture_weights @ self.alternative_reports).reshape(-1, len(bank.LAWS), len(query.CUTS) + 1)
        log_evidence = log_total[:, None] - log(len(self.log_alternatives)) - evidence.upper
        updated = (log_evidence[:, None, None, :] + np.log(report_probs)[:, :, :, None]
                   - self.log_upper.transpose(1, 2, 0)[None])
        remaining_distance = np.zeros(report_probs.shape)
        for members in self.conflicts:
            still_present = (~evidence.removed[:, members]).all(axis=1)
            distance = np.maximum(0., -log(safety.LAW_ERROR) - updated[..., members].max(axis=3))
            remaining_distance = np.maximum(remaining_distance, np.where(still_present[:, None, None], distance, 0.))
        forecast = (report_probs * remaining_distance).sum(axis=2)
        return np.lexsort((entropy, forecast), axis=1)[:, 0]


def evaluate(family, model, testing):
    names = np.asarray(bank.LAWS)
    for law in (*bank.LAWS, *query.MIXTURES):
        sources = [bank.LAWS.index(label) for label in query.MIXTURES.get(law, (law,))]
        seed = int.from_bytes(sha256(f'{NAMESPACE}:{family}:{law}'.encode()).digest()[:8], 'big')
        rng = np.random.default_rng(seed)
        assignment = rng.choice(sources, size=(LIMIT, PATHS))
        samples = rng.integers(bank.RESETS, size=assignment.shape)
        truth = testing[sources].mean(axis=(0, 2))
        for method in METHODS:
            with patch.object(safety, 'PATHS', PATHS):
                evidence = safety.Evidence(model)
            queries = Counter()
            for count in range(LIMIT + 1):
                if count in CHECKPOINTS:
                    remaining = (~evidence.removed) @ MASK
                    accepted = model.guarantees[remaining] >= query.TARGET
                    actual = model.plans[remaining] @ truth
                    left = Counter(remaining)
                    query_counts = ';'.join(f'{name}={queries[name]}' for name in bank.LAWS)
                    law_counts = ';'.join(f'{"+".join(names[(subset & MASK) != 0]) or "none"}={left[subset]}'
                                          for subset in sorted(left))
                    yield dict(family=family, regime=law, method=method, probes=count, paths=PATHS,
                               reserved_interactions=count * (bank.design.FAMILIES[family].horizon + 1),
                               accepted=float(accepted.mean()), good=float((accepted & (actual >= query.TARGET)).mean()),
                               low=float((accepted & (actual < query.TARGET)).mean()),
                               falsified=float((remaining == 0).mean()), gain=float((accepted * actual).mean()),
                               queries=query_counts, remaining=law_counts)
                if count < LIMIT:
                    actions = model.choices(evidence, method)
                    queries.update(names[actions])
                    evidence.update(actions, testing[assignment[count], actions, samples[count]], confirming=False)


def calculate(workers):
    identities = product(bank.design.NOMINATIONS, bank.LAWS, bank.LAWS, (FIT, TEST))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = dict(pool.map(partial(bank.assess, namespace=NAMESPACE), identities))
    for family in bank.design.NOMINATIONS:
        fitted, checked = np.asarray([[[records[family, law, candidate, cohort][0] for candidate in bank.LAWS]
                                      for law in bank.LAWS] for cohort in (FIT, TEST)])
        yield from evaluate(family, ComparedBank(fitted), checked)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    write_csv(args.output, list(calculate(args.workers)))

"""Validate decision-relevant triangulation costs from complete-plan returns."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.triangulation_complete_plan_development import SIZE, subdivisions


MODELS = tuple(product((False, True), (1., 2.), (0., 1., 2.), (0., 1., 2.), (.04, .08, .16)))
STATIONARY = (False, 1., 1., 0., .08)
LAWS = {'stationary': STATIONARY, 'changed_cost': (False, 1., 1., 1., .08),
        'bottleneck': (True, 1., 1., 0., .08), 'weak_hub': STATIONARY}
SCOUT_COUNTS, CHECKS, DRAWS, CONTEXTS = (12, 36), 8, 16, 96
HAZARD_LOSS, QUALITY_LOW, RELEASE_MARGIN = -.25, .986, .02


@dataclass(frozen=True)
class Context:
    predicted: np.ndarray
    weak_hub: np.ndarray
    quality: float
    random_tree: int
    logged_tree: int
    outside_logging: np.ndarray
    weights: np.ndarray

    def returns(self, law):
        genuine = self.predicted[MODELS.index(LAWS[law])] * self.quality
        return np.where(self.weak_hub, HAZARD_LOSS, genuine) if law == 'weak_hub' else genuine


class Catalogue:
    def __init__(self):
        counts = subdivisions(0, SIZE - 1)
        trees = [tuple(edge for edge in tree if edge != (0, SIZE - 1)) for tree in counts]
        self.left, self.right = np.moveaxis(np.asarray(trees), 2, 0)
        self.span = self.right - self.left
        self.degree = np.count_nonzero((self.left[..., None] == np.arange(SIZE))
                                      | (self.right[..., None] == np.arange(SIZE)), axis=1)
        self.multiplicity = list(counts.values())
        self.outside_logging = self.degree.max(axis=1) >= 4
        self.logged = [0 if outside else count
                       for count, outside in zip(self.multiplicity, self.outside_logging, strict=True)]
        model = np.asarray(MODELS)
        self.peak, self.weights, self.scales = model[:, 0, None], model[:, 1:4], model[:, 4, None]

    def context(self, rng, *, restricted):
        values = np.asarray([rng.randint(1, 7) for _ in range(SIZE)])
        terms = np.stack((self.span * (SIZE - self.span), values[self.left] + values[self.right],
                          2 * values[self.left] * values[self.right]))
        edge_cost = np.einsum('mf,fpe->mpe', self.weights, terms)
        total = np.where(self.peak, edge_cost.max(axis=2), edge_cost.sum(axis=2))
        gain = np.maximum(0., 1. - self.scales * (total - total.min(axis=1, keepdims=True)))
        hazard = np.any((self.degree >= 4) & (values <= 3), axis=1)
        indices = range(len(self.multiplicity))
        picked, = rng.choices(indices, weights=self.multiplicity, k=1)
        quality = rng.uniform(QUALITY_LOW, 1.)
        logged = rng.choices(indices, weights=self.logged, k=1)[0] if restricted else picked
        return Context(gain, hazard, quality, picked, logged, self.outside_logging & restricted, values)


def retain(models, predicted, observed):
    compatible = (predicted * QUALITY_LOW <= observed + 1e-12) & (observed <= predicted + 1e-12)
    return models & compatible


def candidate(context, models):
    lower = context.predicted[models].min(axis=0) * QUALITY_LOW
    tree = int(lower.argmax())
    return tree if lower[tree] >= RELEASE_MARGIN else None


def choose(context, models, probe):
    if probe == 'candidate':
        tree = candidate(context, models)
        if tree is not None:
            return tree
    if probe == 'disagreement':
        width = np.ptp(context.predicted[models], axis=0)
        if width.max() > 1e-12:
            return int(width.argmax())
    return context.random_tree if probe == 'uniform' else context.logged_tree


def outcomes(law, fitting, diagnostics, target, probes):
    versions = np.ones(len(MODELS), dtype=bool)
    observed = 0
    for record in fitting:
        payoff = record.returns(law)[record.logged_tree]
        observed += payoff > 0
        versions = retain(versions, record.predicted[:, record.logged_tree], payoff)
    for probe in probes:
        models, tests, flags, losses = versions.copy(), 0, 0, 0
        if probe != 'offline':
            for record in diagnostics:
                if not models.any():
                    break
                selected = choose(record, models, probe)
                payoff = record.returns(law)[selected]
                losses += payoff < 0
                tests += 1
                next_models = retain(models, record.predicted[:, selected], payoff)
                flags += not np.array_equal(models, next_models)
                models = next_models
        results, oracle, deployed, displacement = [], [], 0, 0
        for context in target:
            actual = context.returns(law)
            tree = candidate(context, models) if models.any() else None
            deployed += tree is not None
            displacement += tree is not None and context.outside_logging[tree]
            results.append(actual[tree] if tree is not None else 0.)
            oracle.append(max(0., actual.max()))
        yield dict(probe=probe, positive_logs=observed, fitting_models=int(versions.sum()),
                   remaining_models=int(models.sum()), checks=tests, informative_checks=flags,
                   check_harms=losses, deployed=deployed, outside_logging=displacement,
                   harmed=sum(value < 0 for value in results),
                   oracle_fraction=sum(results) / sum(oracle), falsified=not models.any())


def study(*, matched_offline):
    catalogue = Catalogue()
    namespace = 'matched-public-tuples' if matched_offline else 'disclosed-triangulation'
    target_rng = Random(f'{namespace}-local-cost-assessment')
    target = tuple(catalogue.context(target_rng, restricted=matched_offline) for _ in range(CONTEXTS))
    probes = ('offline', 'logged', 'uniform', 'disagreement', 'candidate') if matched_offline else (
        'offline', 'uniform', 'disagreement', 'candidate')
    laws = ('stationary', 'weak_hub') if matched_offline else LAWS
    for draw in range(DRAWS):
        rng = Random(f'{namespace}-local-cost-development:{draw}')
        logs = tuple(catalogue.context(rng, restricted=matched_offline) for _ in range(max(SCOUT_COUNTS)))
        checks = tuple(catalogue.context(rng, restricted=matched_offline) for _ in range(CHECKS))
        if matched_offline and any(row.weak_hub[row.logged_tree] for row in (*logs, *checks)):
            raise ValueError('the restricted logging support must match both payoff laws')
        for law, episodes in product(laws, SCOUT_COUNTS):
            for result in outcomes(law, logs[:episodes], checks, target, probes):
                yield dict(law=law, episodes=episodes, draw=draw, assessment_contexts=CONTEXTS, **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--matched-offline', action='store_true')
    args = parser.parse_args()
    write_csv(args.output, list(study(matched_offline=args.matched_offline)))

"""Test diagnosis and recertification after a complete-policy structural failure."""

import argparse
from dataclasses import dataclass
from itertools import product
from math import log, sqrt
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import triangulation_terminal_structure_development as original
from wide_transfer.study import upper_binomial


LAWS = 'stationary', 'weak_hub', 'two_hub'
ARMS = 'withdraw', 'logged_scope', 'uniform_repair', 'targeted_repair'
HAZARDS = ((0, 0), *product(range(3, 7), range(1, 6)))
FITTING, DETECT, REPAIR, AUDIT, DRAWS, ASSESS = 36, 8, 8, 72, 16, 96
MARGIN, RISK, TAIL = .02, .05, .025


@dataclass(frozen=True)
class Frame:
    context: original.Context
    hazard: np.ndarray
    extra: np.ndarray

    def payoff(self, law):
        if law == 'stationary':
            return self.context.returns('stationary')
        weak = self.context.returns('weak_hub')
        return np.where(self.extra, original.HAZARD_LOSS, weak) if law == 'two_hub' else weak


class Catalogue(original.Catalogue):
    def draw(self, rng):
        context = self.context(rng, restricted=True)
        threshold = np.asarray(HAZARDS)
        edges = (self.degree[None] >= threshold[:, 0, None, None]) & (
            context.weights <= threshold[:, 1, None, None])
        hazard = edges.any(axis=2)
        extra = (np.sum((self.degree >= 3) & (context.weights >= 5), axis=1) >= 2) & context.outside_logging
        return Frame(context, hazard, extra)


def lower_gain(frame, models):
    return frame.context.predicted[models].min(axis=0) * original.QUALITY_LOW


def choose(gain, allowed):
    feasible = np.where(allowed, gain, 0.)
    tree = int(feasible.argmax())
    return tree if feasible[tree] >= MARGIN else None


def repair_choice(frame, costs, hazards, *, targeted):
    if not targeted:
        return frame.context.random_tree
    projected = frame.hazard[hazards]
    score = lower_gain(frame, costs)
    current = score[~projected.any(axis=0)].max(initial=0.)
    uncertainty = projected.mean(axis=0)
    distinguish = uncertainty * (1. - uncertainty) * np.maximum(0., score - current)
    return int(distinguish.argmax()) if distinguish.max() > 1e-12 else None


def detected_model(law, catalogue, logs, detection):
    costs = np.ones(len(original.MODELS), dtype=bool)
    hazards = np.ones(len(HAZARDS), dtype=bool)
    for frame in logs:
        tree = frame.context.logged_tree
        value = frame.payoff(law)[tree]
        costs = original.retain(costs, frame.context.predicted[:, tree], value)
        hazards &= frame.hazard[:, tree] == (value < 0)
    if not costs.any():
        raise ValueError('the matched baseline histories must support the original graph')
    for index, frame in enumerate(detection, 1):
        tree = choose(lower_gain(frame, costs), np.ones_like(catalogue.outside_logging))
        if tree is None:
            continue
        harmed = frame.payoff(law)[tree] < 0
        hazards &= frame.hazard[:, tree] == harmed
        if harmed:
            return costs, hazards, True, index
    return costs, hazards, False, len(detection)


def fit_hazards(law, costs, hazards, diagnostics, *, targeted):
    trials = losses = 0
    for frame in diagnostics:
        if not hazards.any():
            break
        tree = repair_choice(frame, costs, hazards, targeted=targeted)
        if tree is None:
            continue
        harmed = frame.payoff(law)[tree] < 0
        hazards &= frame.hazard[:, tree] == harmed
        trials += 1
        losses += harmed
    return trials, losses


def evaluate(law, arm, catalogue, costs, hazards, detected, diagnostics, audit, assessment):
    trials = losses = 0
    if detected and arm.endswith('_repair'):
        trials, losses = fit_hazards(law, costs, hazards, diagnostics, targeted=arm == 'targeted_repair')

    def select(frame):
        gain = lower_gain(frame, costs)
        if not detected:
            return choose(gain, np.ones_like(catalogue.outside_logging))
        if arm == 'logged_scope':
            return choose(gain, ~catalogue.outside_logging)
        if arm.endswith('_repair') and hazards.any():
            return choose(gain, ~frame.hazard[hazards].any(axis=0))
        return None

    def score(frames):
        returns, exposure, displacement = [], 0, 0
        for frame in frames:
            tree = select(frame)
            exposure += tree is not None
            displacement += tree is not None and catalogue.outside_logging[tree]
            returns.append(frame.payoff(law)[tree] if tree is not None else 0.)
        return np.asarray(returns), exposure, displacement

    measured, tested, _ = score(audit)
    failures = int(np.count_nonzero(measured < 0))
    upper = upper_binomial(failures, tested, TAIL)
    lower = float(measured.mean()) - (1. - original.HAZARD_LOSS) * sqrt(log(1. / TAIL) / (2 * len(audit)))
    approved = upper is not None and upper <= RISK and lower >= MARGIN
    observed, deployed, unsupported = score(assessment) if approved else (np.zeros(len(assessment)), 0, 0)
    oracle = sum(max(0., frame.payoff(law).max()) for frame in assessment)
    return dict(arm=arm, detected=detected, repair_checks=trials, repair_losses=losses, feasible_hazards=int(hazards.sum()),
                audit_exposures=tested, audit_losses=failures, upper_harm=upper, lower_gain=lower, approved=approved,
                deployed=deployed, outside_logging=unsupported, harmed=int(np.count_nonzero(observed < 0)),
                oracle_fraction=float(observed.sum()) / oracle)


def study():
    space = Catalogue()
    assess_rng = Random('new-triangulation-hazard-repair-assessment')
    assessment = tuple(space.draw(assess_rng) for _ in range(ASSESS))
    for draw in range(DRAWS):
        rng = Random(f'new-triangulation-hazard-repair:{draw}')
        logs, first, treatment, audit = (tuple(space.draw(rng) for _ in range(n))
                                       for n in (FITTING, DETECT, REPAIR, AUDIT))
        for law in LAWS:
            costs, hazards, alarm, probes = detected_model(law, space, logs, first)
            for arm in ARMS:
                measurement = evaluate(law, arm, space, costs, hazards.copy(), alarm, treatment, audit, assessment)
                yield dict(law=law, draw=draw, detection_checks=probes, detection_losses=int(alarm), **measurement)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))

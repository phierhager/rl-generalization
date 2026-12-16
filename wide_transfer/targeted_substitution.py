"""Rank candidate substitutions using randomized protected return contrasts."""

from dataclasses import dataclass
from random import Random

import numpy as np

from wide_transfer.substitution_control import ScheduleHistory, SeenPublic


def decision_features(candidate, context, command, reference, age):
    feedback = candidate.base
    values = (feedback.representation.features(context) - feedback.center) / feedback.scale
    normalized = np.clip(values, -6., 6.)
    scores = feedback.head(normalized)
    chosen = scores[feedback.actions.index(command)] if command in feedback.actions else 0.
    prior = scores[feedback.actions.index(reference)] if reference in feedback.actions else 0.
    margin = float(np.clip(chosen - prior, -1., 1.))
    deviation = float(np.mean(np.abs(normalized)))
    return np.array([age, age ** 2, age ** 3, margin, margin * age, margin ** 2,
                     float(np.clip(chosen, -1., 1.)), deviation, deviation * age])


class SingleIntervention:
    def __init__(self, reference, candidate, horizon, seed, earliest, swap):
        self.reference, self.candidate = reference, candidate
        self.horizon, self.earliest, self.swap = horizon, earliest, swap
        self.fallback = reference.fallback
        self.representation = ScheduleHistory(reference, candidate, horizon, "reference", seed)
        self.guards, self.table = {}, SeenPublic()
        self.features = None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        prior = self.reference.action(context.reference, remaining)
        if self.features is None and context.age >= self.earliest:
            proposed = self.candidate.action(context.candidate, remaining)
            if prior != proposed:
                self.features = decision_features(self.candidate, context.candidate, proposed, prior,
                                                  context.age / self.horizon)
                if self.swap:
                    return proposed
        return prior


@dataclass(frozen=True)
class Rank:
    center: np.ndarray
    spread: np.ndarray
    coefficients: np.ndarray
    threshold: float
    acceptance: float

    def scores(self, values):
        normalized = np.clip((values - self.center) / self.spread, -5., 5.)
        return np.min(normalized @ self.coefficients, axis=-1)


def fit(samples):
    if len(samples) < 48:
        return None
    values, credits = (np.asarray(column) for column in zip(*samples, strict=True))
    center = values.mean(axis=0)
    spread = np.maximum(.025, values.std(axis=0))
    features = np.clip((values - center) / spread, -5., 5.)
    models = []
    for offset in (0, 1):
        training, validation = features[offset::2], features[1 - offset::2]
        outcomes = credits[offset::2]
        normal = training.T @ training + 2. * np.eye(features.shape[1])
        coefficient = np.linalg.solve(normal, training.T @ (outcomes - outcomes.mean()))
        scores = validation @ coefficient
        accepted = scores >= np.median(scores)
        held_out = credits[1 - offset::2]
        if (min(int(accepted.sum()), int((~accepted).sum())) < 6
                or held_out[accepted].mean() <= held_out[~accepted].mean()):
            return None
        models.append(coefficient)
    coefficients = np.stack(models, axis=1)
    selected_score = np.min(features @ coefficients, axis=1)
    threshold = float(np.median(selected_score))
    acceptance = float(np.mean(selected_score >= threshold))
    if not .2 <= acceptance <= .8:
        return None
    return Rank(center, spread, coefficients, threshold, acceptance)


class TargetedPolicy:
    def __init__(self, reference, candidate, horizon, mode, ranking, seed):
        self.reference, self.candidate = reference, candidate
        self.fallback = reference.fallback
        self.horizon, self.mode, self.ranking = horizon, mode, ranking
        schedule = "fixed_quarter" if mode == "plain_quarter" or ranking is None else "fixed_half"
        self.representation = ScheduleHistory(reference, candidate, horizon, schedule, seed)
        self.random = Random(f"acceptance:{seed}")
        self.guards, self.table = {}, SeenPublic()
        self.actions = self.changed = self.opportunities = 0

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        self.actions += 1
        prior = self.reference.action(context.reference, remaining)
        if context.age not in context.slots:
            return prior
        proposed = self.candidate.action(context.candidate, remaining)
        if proposed == prior:
            return prior
        self.opportunities += 1
        if self.mode == "plain_quarter" or self.ranking is None:
            accepted = True
        elif self.mode == "random_half":
            accepted = self.random.random() < self.ranking.acceptance
        else:
            values = decision_features(self.candidate, context.candidate, proposed, prior, context.age / self.horizon)
            accepted = self.ranking.scores(values) >= self.ranking.threshold
        self.changed += int(accepted)
        return proposed if accepted else prior

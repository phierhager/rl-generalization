"""Propose a goal-relative controller when observations identify its readout."""

from collections import Counter

import numpy as np

from online_study.experiment import UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Representation
from wide_transfer.develop import aligned_plan
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.spatial_goal import GoalProjection, SpatialToken
from wide_transfer.transport_learner import Translated, restore as restore_raw
from wide_transfer.typed_portfolio import PortfolioFit


def views(trial):
    observations = [trial.observation, *(result.observation for _, _, result in trial.trace)]
    return [obs.view if isinstance(obs, SpatialToken) else None for obs in observations]


def contrast_data(trials, baseline):
    folds = [[[], []], [[], []]]
    shapes = Counter(view[0].shape for trial_views, _ in trials for view in trial_views
                     if view is not None and view[0].size <= 256)
    if not shapes:
        return folds
    shape = shapes.most_common(1)[0][0]
    for index, (trial_views, returned) in enumerate(trials):
        success = returned > baseline
        fold = folds[index % len(folds)]
        if success and trial_views[-1] is not None and trial_views[-1][0].shape == shape:
            fold[1].append(trial_views[-1])
        background = [view for view in trial_views[:len(trial_views) - int(success)]
                      if view is not None and view[0].shape == shape]
        if background:
            indices = np.linspace(0, len(background) - 1, min(6, len(background)), dtype=int)
            fold[0].extend(background[i] for i in indices)
    return folds


class GoalRepresentation:
    def __init__(self, projection):
        self.projection = projection
        self.expected_shape = projection.shape
        self.cache = {}

    def start(self, observation):
        if not isinstance(observation, SpatialToken) or observation.view[0].shape != self.expected_shape:
            return (-1,)
        if observation not in self.cache:
            self.cache[observation] = self.projection.token(observation.view, False)
        return (self.cache[observation],)

    def advance(self, context, action, observation):
        return self.start(observation)


class ProjectedController(Controller):
    def __init__(self, controller, projection):
        super().__init__(GoalRepresentation(projection), controller.fallback, controller.table)

    def record(self):
        compact = Controller(Representation(), self.fallback, self.table).record()
        projection = self.representation.projection
        return dict(compact, goal_view=projection.record(), view_shape=self.representation.expected_shape)


class StructuredFit(PortfolioFit):
    def bank(self):
        bank = super().bank()
        if not any(isinstance(trial.observation, SpatialToken) for trial in self.trials):
            return bank
        observation_views = [(views(trial), trial.returned) for trial in self.trials]
        folds = contrast_data(observation_views, self.state.reference)
        projection = GoalProjection(folds)
        if projection.anchor is None:
            return bank
        representation = GoalRepresentation(projection)
        state = LearningState(self.state.interface, UNINFORMATIVE)
        state.models = state.models[:1]
        state.fallback_returns.append(self.state.reference)
        for trial in self.trials:
            start = representation.start(trial.observation)[0]
            steps = [(remaining, action, result._replace(observation=representation.start(result.observation)[0]))
                     for remaining, action, result in trial.trace]
            state.learn(start, steps)
        compact = aligned_plan(PlanningModel(state.models[0], state), 0.25)
        del bank["history" if "history" in bank else "context"]
        bank["goal_view"] = ProjectedController(compact, projection)
        return bank


def restore(record, horizon):
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        return Translated(restore(record["transport"], horizon), dict(record["mapping"]))
    if "goal_view" in record:
        projection = GoalProjection.restore(record["goal_view"])
        projection.shape = tuple(record["view_shape"])
        return ProjectedController(Controller.restore(record, horizon), projection)
    return restore_raw(record, horizon)

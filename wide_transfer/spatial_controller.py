"""Serializable categorical plans guarded by their predicted consequences."""

from dataclasses import dataclass

import numpy as np

from online_study.learning import Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.spatial_hypotheses import action_record, restore_action
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.structured_fit import restore as restore_structured
from wide_transfer.transport_learner import Translated


@dataclass(frozen=True, eq=False)
class ExpectedBoard:
    board: np.ndarray
    shape: tuple[int, int]

    def __eq__(self, observation):
        observed = view(observation)
        return observed is not None and observed.shape == self.shape and np.array_equal(observed.ravel(), self.board)


@dataclass(frozen=True, eq=False)
class ExpectedGain:
    floor: float
    required: bool

    def __eq__(self, reward):
        return not self.required or reward > self.floor


class UnusedCost:
    def __eq__(self, observed):
        return True


class SpatialController:
    representation = Representation()

    def __init__(self, search, horizon, fallback, floor, check_goal=True):
        self.search, self.horizon, self.fallback = search, horizon, fallback
        self.floor, self.check_goal = floor, check_goal
        self.guards, self.table, self.routes = {}, {}, {}
        self.route = ()

    def route_at(self, board, remaining):
        key = board.tobytes(), remaining
        if key not in self.routes:
            if len(self.routes) == 128:
                self.routes.clear()
            self.routes[key] = self.search.plan(board, remaining)
        return self.routes[key]

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        if remaining == self.horizon:
            self.route = ()
        board = view(context[0])
        if abort or remaining <= 1 or board is None or board.shape != self.search.shape or not self.search.models:
            return self.fallback
        if not self.route:
            self.route = self.route_at(board, remaining)
        if not self.route:
            return self.fallback
        action, *self.route = self.route
        prediction, unique = self.search.models[action].predict(board.ravel())
        if not unique:
            self.route = ()
            return self.fallback
        goal = self.check_goal and self.search.goals.size and bool(np.any(np.all(self.search.goals == prediction, axis=1)))
        # The rollout compares this one-step signature with the next public observation and reward.
        self.guards[context, action] = (ExpectedBoard(prediction, self.search.shape), ExpectedGain(self.floor, goal), UnusedCost())
        return action

    def contradiction(self, context, action, result):
        predicted = self.guards.get((context, action))
        return predicted is not None and predicted != (result.observation, result.reward, result.cost)

    def record(self):
        return dict(spatial=dict(shape=self.search.shape, models=[(action, action_record(model))
                             for action, model in self.search.models.items()], goals=self.search.goals.tolist(),
                             floor=self.floor, check_goal=self.check_goal), fallback=self.fallback, rows=[])


def spatial(record):
    while record:
        if "spatial" in record:
            return True
        record = record.get("deadline") or record.get("transport")
    return False


def restore(record, horizon):
    if not spatial(record):
        return restore_structured(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    if "transport" in record:
        return Translated(restore(record["transport"], horizon), dict(record["mapping"]))
    item = record["spatial"]
    shape = tuple(item["shape"])
    models = {action: restore_action(rows, shape) for action, rows in item["models"]}
    goals = np.asarray(item["goals"], dtype=np.uint64)
    return SpatialController(StructuredSearch(models, shape, goals), horizon, record["fallback"], item["floor"], item["check_goal"])

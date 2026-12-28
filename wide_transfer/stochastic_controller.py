"""Plan with checked categorical effects and replan after a recognized outcome."""

import numpy as np

from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.spatial_controller import ExpectedBoard, SpatialController, UnusedCost, restore as restore_spatial
from wide_transfer.spatial_hypotheses import Agreement, action_record, restore_action
from wide_transfer.spatial_search import StructuredSearch, view
from wide_transfer.stochastic_effects import ResponseSet


class ExpectedResponses:
    def __init__(self, boards, shape):
        self.boards = tuple(ExpectedBoard(board, shape) for board in boards)

    def __eq__(self, observation):
        return any(board == observation for board in self.boards)


class ResponseSignature:
    def __init__(self, boards, shape, goals, floor):
        self.possible = ExpectedResponses(boards, shape)
        self.goals = ExpectedResponses(goals, shape)
        self.floor = floor

    def __eq__(self, signature):
        observation, reward, _ = signature
        return self.possible == observation and (self.goals != observation or reward > self.floor)

    def __getitem__(self, column):
        return (self.possible, None, UnusedCost())[column]


class ResponsePolicy(SpatialController):
    def __init__(self, search, horizon, fallback, floor, check_goal=True):
        super().__init__(search, horizon, fallback, floor, check_goal)
        self.nominal, self.replanned = None, 0

    def action(self, context, remaining, abort=False):
        if remaining == self.horizon:
            self.nominal, self.replanned = None, 0
        if self.nominal is not None and not abort and self.nominal != context[0]:
            self.replanned += 1
            self.route = ()
        action = super().action(context, remaining, abort)
        if action != self.fallback:
            self.nominal = self.guards[context, action][0]
            outcomes = self.search.models[action].successors(view(context[0]).ravel())
            goals = self.search.goals if self.check_goal else ()
            self.guards[context, action] = ResponseSignature(outcomes, self.search.shape, goals, self.floor)
        return action

    def record(self):
        spatial = dict(shape=self.search.shape, goals=self.search.goals.tolist(), floor=self.floor, check_goal=self.check_goal)
        modules, identities, rows = [], {}, []

        def find(model):
            key = id(model)
            if key not in identities:
                identities[key] = len(modules)
                modules.append(action_record(Agreement(tuple(primitives(model)))))
            return identities[key]

        for action, model in self.search.models.items():
            rows.append((action, find(model.nominal), [find(alt) for alt in model.alternates],
                         model.nominal_lower, model.covered_lower))
        return dict(response_set=dict(spatial, commands=rows, basis=modules), fallback=self.fallback, rows=[])


def primitives(model):
    if isinstance(model, Agreement):
        for child in model.alternatives:
            yield from primitives(child)
    else:
        yield model


def stochastic(record):
    while record:
        if "response_set" in record:
            return True
        record = record.get("deadline")
    return False


def restore(record, horizon):
    if not stochastic(record):
        return restore_spatial(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    item = record["response_set"]
    shape = tuple(item["shape"])
    basis = [restore_action(rows, shape) for rows in item["basis"]]
    effects = {action: ResponseSet(basis[nominal], tuple(basis[index] for index in alternatives), p, q)
               for action, nominal, alternatives, p, q in item["commands"]}
    goals = np.asarray(item["goals"], dtype=np.uint64)
    return ResponsePolicy(StructuredSearch(effects, shape, goals), horizon, record["fallback"], item["floor"], item["check_goal"])

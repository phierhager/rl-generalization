"""Use complementary state representations to discover and compose proposals."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from random import Random

import numpy as np

from online_external_frontier import Explorer
from online_study.experiment import UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Predictor, Representation
from online_study.worlds import Interface
from wide_transfer.core import episode
from wide_transfer.develop import aligned_plan
from wide_transfer.encoding import category, numeric
from wide_transfer.history_development import Anchored, AnchoredExplorer


@dataclass(frozen=True)
class TypedInterface(Interface):
    features: int = 0
    feedback_pairs: tuple[tuple[int, int], ...] = ()


class NumericalTokens:
    """Keep the seven-bin predictive readout and raw centered sign features."""

    def __init__(self, low, high):
        self.low, self.high = (np.asarray(bound, dtype=float).ravel() for bound in (low, high))
        finite = np.isfinite(self.low) & np.isfinite(self.high)
        self.center = np.zeros_like(self.low)
        self.center[finite] = (self.low[finite] + self.high[finite]) / 2
        self.previous = None

    @property
    def features(self):
        return 2 * len(self.center)

    def reset(self):
        self.previous = None

    def read(self, observation, revision=False):
        values = np.asarray(observation, dtype=float).ravel()
        difference = np.zeros_like(values) if self.previous is None else values - self.previous
        self.previous = values.copy()
        signs = np.concatenate((values > self.center, difference > 0))
        flags = sum(int(positive) << bit for bit, positive in enumerate(signs))
        token = numeric(values, self.low, self.high)
        if revision:
            token = category(("new observation map", token))
        return (token << self.features) | flags


@dataclass(frozen=True)
class Feedback:
    feature: int
    lower: int
    upper: int
    fallback: int
    representation = Representation()

    @property
    def guards(self):
        return {}

    @property
    def table(self):
        return {}

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        return self.upper if context[0] & (1 << self.feature) else self.lower

    def contradiction(self, context, action, result):
        return False

    def record(self):
        return dict(feedback=(self.feature, self.lower, self.upper), fallback=self.fallback, rows=[])


class ContextController(Controller):
    def __init__(self, fine, compact):
        super().__init__(Anchored(), fine.fallback, fine.table, fine.guards)
        self.compact = compact

    def action(self, context, remaining, abort=False):
        if context in self.table:
            return super().action(context, remaining, abort)
        return self.compact.action((context[0],), remaining, abort)

    def record(self):
        tabular = Controller(Representation(), self.fallback, self.table, self.guards).record()
        return dict(tabular, anchored=True, compact=self.compact.record())


def restore(record, horizon):
    if "feedback" in record:
        return Feedback(*record["feedback"], record["fallback"])
    policy = Controller.restore(record, horizon)
    if record.get("anchored"):
        return ContextController(policy, Controller.restore(record["compact"], horizon))
    return policy


class Exploration:
    """Collect evidence in both raw and cue-conditioned state spaces."""

    def __init__(self, actions, seed):
        self.compact = Explorer(actions, f"compact:{seed}", reward_guided=True)
        self.anchored = AnchoredExplorer(actions, f"anchored:{seed}", reward_guided=True)
        self.completed = 0
        self.enabled = False

    def begin(self):
        self.anchored.reset()
        self.enabled = self.completed % 2 == 1
        self.completed += 1

    def action(self, observation):
        if self.anchored.anchor is None:
            self.anchored.anchor = observation
        return self.anchored.action(observation) if self.enabled else self.compact.action(observation)

    def learn(self, observation, action, outcome):
        self.compact.learn(observation, action, outcome)
        self.anchored.learn(observation, action, outcome)

    def replay(self, trial):
        self.anchored.anchor = trial.observation
        observation = trial.observation
        for remaining, action, outcome in trial.trace:
            self.learn(observation, action, outcome._replace(done=outcome.done and remaining > 1))
            observation = outcome.observation


def feedback_catalogue(interface, seed):
    rules = [Feedback(feature, high if flip else low, low if flip else high, interface.fallback)
             for feature, (low, high), flip in product(range(interface.features), interface.feedback_pairs,
                                                       (False, True))]
    Random(seed).shuffle(rules)
    return rules


class PortfolioFit:
    def __init__(self, interface, seed, baseline):
        self.state = LearningState(interface, UNINFORMATIVE)
        self.state.fallback_returns.append(baseline)
        self.anchor = Predictor(Anchored())
        self.state.models.append(self.anchor)
        self.state.multiplicity[self.anchor.representation.kind] += 1
        actions = tuple(action for action in interface.protected if action != interface.fallback)
        self.explore = Exploration(actions, seed)
        self.rules = feedback_catalogue(interface, seed)
        self.uses = defaultdict(list)
        self.feedback_turn = 0
        self.trials = []

    def advance(self, environment, limit, effort):
        start = environment.spent
        feedback_limit = min(limit, start + effort)
        horizon = environment.interface.horizon
        while self.rules and environment.spent + horizon + 1 <= feedback_limit:
            candidate = self.rules[self.feedback_turn % len(self.rules)]
            self.feedback_turn += 1
            trial = episode(environment, feedback_limit, candidate)
            self.uses[candidate].append(trial.returned)
            self.explore.replay(trial)
            self.learn(trial)
        while environment.spent < limit:
            self.explore.begin()
            trial = episode(environment, limit, explore=self.explore)
            self.learn(trial)

    def learn(self, trial):
        self.trials.append(trial)
        self.state.learn(trial.observation, trial.trace)

    def productive(self):
        return max(self.uses, key=lambda rule: sum(self.uses[rule]) / len(self.uses[rule])) if any(
            max(results) > self.state.reference for results in self.uses.values()) else None

    def bank(self):
        compact_model = PlanningModel(self.state.models[0], self.state)
        compact = aligned_plan(compact_model)
        anchor_model = PlanningModel(self.anchor, self.state)
        anchored = aligned_plan(anchor_model)
        for context, row in anchored.table.items():
            shared = compact.table.get((context[0],), (compact.fallback,) * self.state.interface.horizon)
            counts = self.anchor.sizes
            anchored.table[context] = tuple(action if counts[context, action] >= 8 else shared[index]
                                            for index, action in enumerate(row))
        anchored.guards = {(ctx, action): signature for (ctx, action), signature in anchored.guards.items()
                           if action in anchored.table[ctx]}
        candidates = {"compact": compact, "partial_pool": aligned_plan(compact_model, 0.25),
                      "context": ContextController(anchored, compact)}
        feedback = self.productive()
        if feedback is not None:
            return {"feedback": feedback, **candidates}
        history = next(model for model in self.state.ranked() if model is not self.anchor)
        candidates["history"] = aligned_plan(PlanningModel(history, self.state))
        return candidates

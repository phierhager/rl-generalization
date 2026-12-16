"""Online predictive-state models, finite-horizon controllers, and return audits."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from math import log

import numpy as np


ALPHA = 0.05
GUARD_COUNT = 8
BET_FRACTIONS = np.array([0.25, 0.5, 0.75, 0.9, 0.99])
PLANNING_DISCOUNT = 0.995


@dataclass(frozen=True)
class Representation:
    last_action: bool = False
    memory: tuple[int, ...] = ()

    @property
    def kind(self):
        return int(self.last_action) + len(self.memory)

    def start(self, observation):
        return (observation, *([-1] * self.kind))

    def advance(self, context, action, observation):
        suffix = (action,) if self.last_action else ()
        memory = tuple(observation if token == action else saved
                       for token, saved in zip(self.memory, context[1 + len(suffix):], strict=True))
        return (observation, *suffix, *memory)


def signature(outcome):
    return outcome.observation, outcome.reward, outcome.cost


@dataclass
class Controller:
    representation: Representation
    fallback: int
    table: dict = field(default_factory=dict)
    guards: dict = field(default_factory=dict)

    def action(self, context, remaining, abort=False):
        row = self.table.get(context)
        return self.fallback if abort or row is None else row[remaining - 1]

    def contradiction(self, context, action, outcome):
        expected = self.guards.get((context, action))
        return expected is not None and signature(outcome) != expected

    def record(self):
        # Action rows tend to be constant over much of the planning horizon.
        rows = []
        for context, actions in self.table.items():
            changes = [(i, action) for i, action in enumerate(actions)
                       if i == 0 or action != actions[i - 1]]
            rows.append((context, changes))
        return dict(last_action=self.representation.last_action, memory=self.representation.memory,
                    fallback=self.fallback, rows=rows,
                    guards=[(context, action, result) for (context, action), result in self.guards.items()])

    @classmethod
    def restore(cls, record, horizon):
        representation = Representation(record["last_action"], tuple(record["memory"]))
        table = {}
        for context, changes in record["rows"]:
            stops = [start for start, _ in changes[1:]] + [horizon]
            table[tuple(context)] = tuple(action for (start, action), stop in zip(changes, stops, strict=True)
                                          for _ in range(stop - start))
        guards = {(tuple(context), action): tuple(result) for context, action, result in record["guards"]}
        return cls(representation, record["fallback"], table, guards)


class Predictor:
    def __init__(self, representation):
        self.representation = representation
        self.rows = defaultdict(Counter)
        self.sizes = Counter()
        self.loss = 0.0


class LearningState:
    """Competing partitions of a history tree with a shared coarse backoff."""

    def __init__(self, interface, prior):
        self.interface = interface
        tokens = [action for action in interface.protected if action != interface.fallback]
        representations = [Representation(), Representation(True)]
        representations.extend(Representation(True, memory) for size in (1, 2)
                               for memory in combinations(tokens, size))
        self.models = [Predictor(rep) for rep in representations]
        self.prior = prior
        self.multiplicity = Counter(rep.kind for rep in representations)
        self.starts = Counter()
        self.fallback_returns = []

    @property
    def reference(self):
        return float(np.mean(self.fallback_returns)) if self.fallback_returns else 0.5

    def learn(self, start, steps):
        self.starts[start] += 1
        contexts = [model.representation.start(start) for model in self.models]
        for remaining, action, outcome in steps:
            # The known time limit ends the rollout regardless of the dynamics.
            result = (outcome.observation, outcome.reward, outcome.cost, outcome.done and remaining > 1)
            coarse = (contexts[0], action)
            base = self.models[0]
            backoff = ((base.rows[coarse][result] + 0.125) / (base.sizes[coarse] + 8.0))
            for i, model in enumerate(self.models):
                key = (contexts[i], action)
                row = model.rows[key]
                probability = ((row[result] + 2.0 * backoff) / (model.sizes[key] + 2.0)) if i else backoff
                model.loss -= log(probability)
                row[result] += 1
                model.sizes[key] += 1
                contexts[i] = model.representation.advance(contexts[i], action, outcome.observation)
        if steps and steps[0][1] == self.interface.fallback:
            self.fallback_returns.append(steps[0][2].reward)

    def ranked(self):
        return sorted(self.models, key=lambda model: model.loss - log(self.prior[model.representation.kind])
                      + log(self.multiplicity[model.representation.kind]))


class PlanningModel:
    """Coherent empirical dynamics for one representation and all controllers."""

    def __init__(self, predictor, learner):
        self.rep = predictor.representation
        self.interface = learner.interface
        self.ref = learner.reference
        self.actions = self.interface.protected
        self.fallback = self.actions.index(self.interface.fallback)
        self.starts = Counter({self.rep.start(obs): n for obs, n in learner.starts.items()})
        contexts = set(self.starts)
        for (context, action), row in predictor.rows.items():
            contexts.add(context)
            for observation, _, _, done in row:
                if not done:
                    contexts.add(self.rep.advance(context, action, observation))
        self.contexts = sorted(contexts)
        self.indices = {context: i for i, context in enumerate(self.contexts)}
        self.action_index = {action: i for i, action in enumerate(self.actions)}
        self.shape = (len(self.contexts), len(self.actions))
        self.counts = np.zeros(self.shape)
        self.disagreement = np.ones(self.shape)
        self.guards = {}
        sources, destinations, probabilities, rewards, outcomes = [], [], [], [], []
        for (context, action), row in predictor.rows.items():
            if action == self.interface.fallback:
                continue
            i, j = self.indices[context], self.action_index[action]
            visits = predictor.sizes[context, action]
            self.counts[i, j] = visits
            coarse = learner.models[0]
            coarse_key = ((context[0],), action)
            coarse_row = coarse.rows[coarse_key]
            self.disagreement[i, j] = 0.5 * sum(
                abs(row[result] / visits - coarse_row[result] / coarse.sizes[coarse_key])
                for result in row.keys() | coarse_row.keys()
            )
            observed = {result[:3] for result in row}
            if visits >= GUARD_COUNT and len(observed) == 1:
                self.guards[context, action] = next(iter(observed))
            for result, count in row.items():
                observation, reward, _, done = result
                successor = self.rep.advance(context, action, observation)
                sources.append(i * len(self.actions) + j)
                destinations.append(len(self.contexts) if done else self.indices[successor])
                probabilities.append(count / visits)
                rewards.append(reward)
                outcomes.append(result[:3])
        self.sources = np.array(sources, dtype=np.intp)
        self.destinations = np.array(destinations, dtype=np.intp)
        self.probabilities = np.array(probabilities)
        self.rewards = np.array(rewards)
        self.outcomes = outcomes
        self.counts[:, self.fallback] = len(learner.fallback_returns)
        self.width = 1 / (1 + self.counts)

    def values(self, continuation, guarded=False, unknown=0.0, reward=True):
        next_values = np.append(continuation, 0.0)[self.destinations]
        if guarded:
            next_values = np.where(self.rejected_edges, self.ref, next_values)
        returns = np.minimum(1.0, self.rewards + next_values) if reward else next_values
        values = np.bincount(self.sources, weights=self.probabilities * returns,
                             minlength=self.counts.size).reshape(self.shape)
        values[self.counts == 0] = unknown
        values[:, self.fallback] = self.ref if reward else 0.0
        return values

    def plan(self, probe=None):
        continuation = np.zeros(len(self.contexts))
        information = continuation.copy()
        decisions = []
        for _ in range(self.interface.horizon):
            values = self.values(PLANNING_DISCOUNT * continuation)
            if probe:
                visits = self.counts
                # Score how much a row can move its action value across the relevant
                # decision threshold, then credit future reachable experiments.
                competitors = values.copy()
                best = np.argmax(competitors, axis=1)
                positions = np.arange(len(self.contexts))
                competitors[positions, best] = -1
                threshold = np.broadcast_to(np.max(values, axis=1)[:, None], self.shape).copy()
                threshold[positions, best] = np.max(competitors, axis=1)
                lower = (1 - self.width) * values
                upper = lower + self.width
                sensitivity = np.maximum(0, np.minimum(upper - threshold, threshold - lower))
                local = (self.disagreement + 0.1 * self.width if probe == "disagreement"
                         else (sensitivity + 0.02) * self.width / (2 + visits))
                future = self.values(information, reward=False)
                probe_values = local + 0.8 * future + 0.15 * values
                probe_values[:, self.fallback] = -1
                choices = np.argmax(probe_values, axis=1)
                information = np.max(probe_values, axis=1)
                continuation = np.max(values, axis=1)
            else:
                # Resolve value ties in favor of the measured fallback.
                choices = np.argmax(values, axis=1)
                best = np.max(values, axis=1)
                choices[best <= self.ref] = self.fallback
                continuation = best
            decisions.append(choices)
        table = {context: tuple(self.actions[i] for i in column)
                 for context, column in zip(self.contexts, np.array(decisions).T, strict=True)}
        guards = {(context, action): result for (context, action), result in self.guards.items()
                  if action in table[context]} if not probe else {}
        return Controller(self.rep, self.interface.fallback, table, guards)

    def forecast(self, controller):
        """Estimate paired gain and illustrative bounds for arbitrary unseen rows."""
        start = np.zeros(len(self.contexts))
        for context, count in self.starts.items():
            start[self.indices[context]] = count / sum(self.starts.values())
        self.rejected_edges = np.array([
            (expected := controller.guards.get((self.contexts[row // len(self.actions)],
                                                self.actions[row % len(self.actions)]))) is not None
            and expected != outcome and destination < len(self.contexts)
            for row, outcome, destination in zip(self.sources, self.outcomes, self.destinations, strict=True)
        ], dtype=bool)
        positions = np.arange(len(self.contexts))
        decisions = np.array([[self.action_index[controller.action(ctx, remaining)] for ctx in self.contexts]
                              for remaining in range(1, self.interface.horizon + 1)])
        gain, effects, bounds = [], {}, {}
        for mode, completion in (("nominal", 0.0), ("lower", 0.0), ("upper", 1.0)):
            continuation = np.zeros(len(self.contexts))
            for indices in decisions:
                values = self.values(continuation, guarded=True, unknown=completion)
                if mode != "nominal":
                    values[:, :] = (1 - self.width) * values + self.width * completion
                continuation = values[positions, indices]
            reference = values[:, self.fallback]
            estimate = float(start @ (continuation - reference))
            if mode == "nominal":
                gain.append(estimate)
            else:
                # The opposite reference completion bounds the paired error once
                # the policy takes a different initial action. Shared fallback cancels.
                active = np.array(indices) != self.fallback
                alternate = (1 - self.width[:, self.fallback]) * self.ref + self.width[:, self.fallback] * (1 - completion)
                gain.append(float(start @ np.where(active, continuation - alternate, 0.0)))
            for j, action in enumerate(self.actions):
                if action == self.interface.fallback:
                    continue
                if mode == "nominal":
                    effects[action] = float(start @ (values[:, j] - reference))
                else:
                    bounds.setdefault(action, []).append(float(start @ (values[:, j] - alternate)))
        root_visits = {action: int(sum(self.counts[self.indices[context], j] for context in self.starts))
                       for j, action in enumerate(self.actions) if action != self.interface.fallback}
        return dict(gain=gain[0], lower=gain[1], upper=gain[2], effects=effects, bounds=bounds,
                    root_visits=root_visits)


class PairedAudit:
    """Mixture of predictable bets for bounded, independently reset policy pairs."""

    def __init__(self, attempt):
        if attempt < 1:
            raise ValueError("attempts are numbered from one")
        self.alpha = ALPHA / (attempt * (attempt + 1))
        self.differences = []

    def add(self, candidate_return, fallback_return):
        if not (0 <= candidate_return <= 1 + 1e-12 and 0 <= fallback_return <= 1 + 1e-12):
            raise ValueError("audit rewards must be bounded by one")
        self.differences.append(min(1.0, candidate_return) - min(1.0, fallback_return))

    def log_evidence(self, mean):
        wealth = 1 - BET_FRACTIONS + BET_FRACTIONS * (1 + np.array(self.differences)[:, None]) / (1 + mean)
        log_wealth = np.log(wealth).sum(axis=0)
        largest = log_wealth.max()
        return float(largest + np.log(np.exp(log_wealth - largest).mean()))

    def positive_bound(self):
        threshold = -log(self.alpha)
        if self.log_evidence(0.0) <= threshold:
            return 0.0
        low, high = 0.0, 1.0
        for _ in range(24):
            middle = (low + high) / 2
            if self.log_evidence(middle) > threshold:
                low = middle
            else:
                high = middle
        return low

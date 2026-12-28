"""Track hidden categorical cells using conserved labels and checked actions."""

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from online_study.learning import Representation
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.spatial_controller import SpatialController, UnusedCost
from wide_transfer.spatial_hypotheses import Agreement
from wide_transfer.spatial_permutation import Permutation
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_controller import restore as restore_response


def conserved_labels(trajectories, shape):
    counts = None
    observed = 0
    for trial in trajectories:
        observations = [trial.observation, *(result.observation for _, _, result in trial.trace)]
        seen = False
        for token in observations:
            board = view(token)
            if board is None or board.shape != shape:
                continue
            sample = Counter(map(int, board.ravel()))
            if counts is None:
                counts = sample
            elif sample != counts:
                return None
            seen = True
        observed += seen
    return counts if observed >= 8 else None


@dataclass(frozen=True)
class Belief:
    counts: Counter
    labels: np.ndarray
    known: np.ndarray

    @classmethod
    def empty(cls, counts):
        size = counts.total()
        return cls(counts, np.zeros(size, dtype=np.uint64), np.zeros(size, dtype=bool))

    def measure(self, visible):
        observed = np.isin(visible, np.asarray(tuple(self.counts), dtype=np.uint64))
        if not observed.any() or np.any(self.known & observed & (self.labels != visible)):
            return None
        known = self.known | observed
        labels = np.where(observed, visible, self.labels)
        used = Counter(map(int, labels[known]))
        remaining = self.counts.copy()
        remaining.subtract(used)
        if any(value < 0 for value in remaining.values()):
            return None
        missing = [label for label, amount in remaining.items() if amount > 0]
        if len(missing) == 1:
            labels[~known] = missing[0]
            known[:] = True
        return Belief(self.counts, labels, known)

    def shift(self, source):
        return Belief(self.counts, self.labels[source], self.known[source])


def exact_permutation(effect):
    if isinstance(effect, Agreement):
        alternatives = tuple(exact_permutation(member) for member in effect.alternatives)
        selected = alternatives[0]
        return selected if selected is not None and all(np.array_equal(selected, other) for other in alternatives) else None
    return effect.indices if isinstance(effect, Permutation) and effect.identified else None


def distances_to_visibility(visible, permutations):
    """Count the shortest moves that can expose a cell under a fixed mask."""
    distances = np.full(len(visible), -1, dtype=int)
    origins = np.flatnonzero(visible)
    distances[origins] = 0
    pending = deque(origins)
    while pending:
        destination = pending.popleft()
        for permutation in permutations:
            source = permutation[destination]
            if distances[source] < 0:
                distances[source] = distances[destination] + 1
                pending.append(source)
    return distances


class ExpectedBelief:
    def __init__(self, belief, shape):
        self.belief, self.shape = belief, shape

    def update(self, observation):
        visible = view(observation)
        return self.belief.measure(visible.ravel()) if visible is not None and visible.shape == self.shape else None

    def __eq__(self, observation):
        return self.update(observation) is not None


class BeliefSignature:
    def __init__(self, belief, goals, floor):
        self.expected, self.goals, self.floor = belief, goals, floor

    def __eq__(self, signature):
        token, reward, _ = signature
        decoded = self.expected.update(token)
        if decoded is None:
            return False
        goal = decoded.known.all() and self.goals.size and np.any(np.all(self.goals == decoded.labels, axis=1))
        return not goal or reward > self.floor

    def __getitem__(self, column):
        return (self.expected, None, UnusedCost())[column]


class LatentController:
    representation = Representation()

    def __init__(self, search, counts, horizon, fallback, floor, probes):
        self.search, self.counts = search, counts
        self.horizon, self.fallback, self.floor, self.probes = horizon, fallback, floor, probes
        self.permutations = {action: partial for action, model in search.models.items()
                             if (partial := exact_permutation(model)) is not None}
        self.guards, self.table, self.routes = {}, {}, {}
        self.belief = None
        self.probe_count = self.complete_first = self.complete_later = 0

    def reveal(self, visible):
        if self.probe_count == self.probes or not self.permutations:
            return None
        observed = np.isin(visible, np.asarray(tuple(self.counts), dtype=np.uint64))
        choices = {action: int((~self.belief.known[indices] & observed).sum()) for action, indices in self.permutations.items()}
        command = max(choices, key=choices.get)
        return command if choices[command] else None

    def action(self, context, remaining, abort=False):
        self.guards.clear()
        initial = remaining == self.horizon
        if initial:
            self.belief = Belief.empty(self.counts)
            self.probe_count = self.complete_first = self.complete_later = 0
            self.route = ()
        raw = view(context[0])
        if abort or raw is None or raw.shape != self.search.shape or remaining <= 1:
            return self.fallback
        self.belief = self.belief.measure(raw.ravel())
        if self.belief is None:
            return self.fallback
        if self.belief.known.all():
            if initial:
                self.complete_first = 1
            if self.probe_count:
                self.complete_later = 1
            if not self.route:
                key = self.belief.labels.tobytes(), remaining
                if key not in self.routes:
                    if len(self.routes) == 128:
                        self.routes.clear()
                    self.routes[key] = self.search.plan(self.belief.labels, remaining)
                self.route = self.routes[key]
            if not self.route:
                return self.fallback
            action, *self.route = self.route
            following, identified = self.search.models[action].predict(self.belief.labels)
            if not identified:
                return self.fallback
            self.belief = Belief(self.counts, following, self.belief.known)
        else:
            action = self.reveal(raw.ravel())
            if action is None:
                return self.fallback
            self.probe_count += 1
            self.belief = self.belief.shift(self.permutations[action])
        decoded = ExpectedBelief(self.belief, self.search.shape)
        self.guards[context, action] = BeliefSignature(decoded, self.search.goals, self.floor)
        return action

    def contradiction(self, context, action, result):
        prediction = self.guards.get((context, action))
        return prediction is not None and prediction != (result.observation, result.reward, result.cost)

    def record(self):
        spatial = SpatialController(self.search, self.horizon, self.fallback, self.floor).record()
        return dict(latent=dict(spatial=spatial, counts=sorted(self.counts.items()), probes=self.probes),
                    fallback=self.fallback, rows=[])


def latent(record):
    while record:
        if "latent" in record:
            return True
        record = record.get("deadline")
    return False


def restore(record, horizon):
    if not latent(record):
        return restore_response(record, horizon)
    if "deadline" in record:
        return DeadlineController(restore(record["deadline"], horizon))
    item = record["latent"]
    original = restore_response(item["spatial"], horizon)
    return LatentController(original.search, Counter(dict(item["counts"])), horizon, original.fallback, original.floor, item["probes"])

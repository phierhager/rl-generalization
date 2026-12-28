"""Probe categorical responses and add an independently auditable composition."""

from collections import Counter, defaultdict
from random import Random

from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.improvement_learner import learn_trial
from wide_transfer.repeated_action_fit import RepeatedActionFit
from wide_transfer.spatial_controller import SpatialController
from wide_transfer.spatial_hypotheses import fit_action
from wide_transfer.spatial_search import StructuredSearch, view


MAX_CELLS = 64
PROBE_ROUNDS = 8
PROBE_BUDGET = 1024
SCOUTS = 8
GOALS = 24


class ContextPulse:
    representation = Representation()

    def __init__(self, path, horizon, fallback):
        self.path, self.horizon, self.fallback = path, horizon, fallback
        self.guards, self.table = {}, {}

    def action(self, context, remaining, abort=False):
        index = self.horizon - remaining
        return self.path[index] if remaining > 1 and not abort and index < len(self.path) else self.fallback


def episode_evidence(trials, shape, actions, assignments):
    evidence, counts = [defaultdict(list), defaultdict(list)], [Counter(), Counter()]
    for index, trial in enumerate(trials):
        state = trial.observation
        fold = assignments.get(trial.start, index % 2)
        sampled = set()
        for _, action, result in trial.trace:
            before, after = view(state), view(result.observation)
            state = result.observation
            if action in actions and before is not None and after is not None and before.shape == after.shape == shape:
                evidence[fold][action].append((before.ravel(), after.ravel()))
                sampled.add(action)
        counts[fold].update(sampled)
    stamped = {action: fit_action(evidence[0][action], evidence[1][action], shape) for action in actions
               if min(count[action] for count in counts) >= 3}
    return {action: model for action, model in stamped.items() if model is not None}


def observed_goals(trials, shape, floor):
    selected = {}
    for trial in trials:
        if trial.returned <= floor or not trial.trace:
            continue
        target = view(trial.trace[-1][2].observation)
        if target is not None and target.shape == shape:
            board = target.ravel()
            selected.setdefault(board.tobytes(), board)
    return list(selected.values())[-GOALS:]


def adjacent_targets(models, previous):
    targets = {}
    for board in previous:
        for model in models.values():
            adjacent, valid = model.predict(board)
            if valid:
                targets.setdefault(adjacent.tobytes(), adjacent)
    return list(targets.values())[:GOALS]


class SpatialFit(RepeatedActionFit):
    def __init__(self, interface, seed, baseline, previous):
        super().__init__(interface, seed, baseline)
        self.previous = previous
        self.actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
        self.rng = Random(f"categorical-probes:{seed}")
        self.shape, self.probed = None, False
        self.assignments = {}
        self.cached_source, self.candidate = None, None

    def controller(self, models, targets, check_goal=True):
        interface = self.state.interface
        return SpatialController(StructuredSearch(models, self.shape, targets), interface.horizon, interface.fallback,
                                 self.state.reference, check_goal)

    def probe(self, world, limit):
        interface = world.interface
        samples = []
        for fold in range(PROBE_ROUNDS):
            sequence = list(self.actions)
            self.rng.shuffle(sequence)
            for action in sequence:
                copies = min(interface.horizon - 2, self.rng.randint(1, 3)) if fold % 2 else 0
                prefix = self.rng.choices(self.actions, k=copies)
                if world.spent + len(prefix) + 3 > limit:
                    return samples
                candidate = ContextPulse((*prefix, action), interface.horizon, interface.fallback)
                trial = episode(world, limit, candidate)
                self.assignments[trial.start] = fold % 2
                samples.append(trial)
        return samples

    def scout(self, world, limit, samples):
        models = episode_evidence(samples, self.shape, self.actions, self.assignments)
        if not models:
            return []
        cap = world.interface.horizon + 1
        targets = adjacent_targets(models, self.previous.get(self.shape, ()))
        scouts = []
        for attempt in range(SCOUTS):
            if world.spent + cap > limit:
                break
            controller = self.controller(models, targets if attempt % 2 else (), check_goal=False)
            trial = episode(world, limit, DeadlineController(controller))
            scouts.append(trial)
            if trial.returned > self.state.reference:
                break
            if attempt % 2:
                visited = {board.tobytes() for _, _, result in trial.trace if (board := view(result.observation)) is not None}
                targets = [board for board in targets if board.tobytes() not in visited]
        return scouts

    def advance(self, world, limit, effort):
        start = world.spent
        extra = []
        budget = min(PROBE_BUDGET, (limit - start) // 2, effort)
        if not self.probed and self.actions and world.interface.horizon > 1 and budget >= 2 + 18 * len(self.actions):
            self.probed = True
            reference = Controller(Representation(), world.interface.fallback)
            first = episode(world, limit, reference)
            board = view(first.observation)
            if board is not None and 1 < board.size <= MAX_CELLS:
                self.shape = board.shape
                end = start + budget
                extra = self.probe(world, end)
                extra.extend(self.scout(world, end, extra))
        super().advance(world, limit, max(0, effort - (world.spent - start)))
        for trial in extra:
            learn_trial(self, trial, world.interface.fallback)

    def bank(self):
        bank = super().bank()
        if self.shape is None:
            return bank
        if self.cached_source != len(self.trials):
            self.cached_source = len(self.trials)
            self.candidate = None
            models = episode_evidence(self.trials, self.shape, self.actions, self.assignments)
            if models:
                goals = observed_goals(self.trials, self.shape, self.state.reference)
                if goals:
                    self.previous[self.shape] = goals
                candidate = self.controller(models, goals)
                initials = [board for trial in self.trials[-12:] if (board := view(trial.observation)) is not None
                            and board.shape == self.shape]
                if any(candidate.route_at(board, self.state.interface.horizon) for board in initials):
                    self.candidate = candidate
        if self.candidate is not None:
            bank["spatial"] = self.candidate
        return bank

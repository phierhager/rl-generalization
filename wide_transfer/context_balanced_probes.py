"""Allocate protected action trials within public contexts chosen before intervention."""

from collections import Counter, defaultdict
from functools import partial
from itertools import product
from random import Random

from wide_transfer.core import episode
from wide_transfer.decision_history import MIN_ROUNDS, ResponsePolicy, discover, estimate, probe_actions
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import restore_trial, trace_record
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


DISCOVERY_RESETS = 12
ROUNDS = 10


def anticipation(discovery, base, horizon, start, cues):
    """Rank earlier readings by how often they precede a cue versus other times."""
    windows = defaultdict(list)
    helper = ResponsePolicy(base, horizon, start, {})
    for record in discovery:
        trial = restore_trial(record)
        state = helper.start(trial.observation)
        for _, action, outcome in trial.trace:
            if state.history and start <= state.age < horizon - 1:
                entry = state.observation if helper.available(state) else None
                windows[entry].append(frozenset(state.history))
            state = helper.advance(state, action, outcome.observation)
    bank, relevance = {}, {}
    for cue in cues:
        preceding = windows[cue]
        controls = [history for other, entries in windows.items() if other != cue for history in entries]
        positive = Counter(token for history in preceding for token in history)
        background = Counter(token for history in controls for token in history)
        scores = {}
        for token, total in positive.items():
            rate = (total + .5) / (len(preceding) + 1.)
            base_rate = (background[token] + .5) / (len(controls) + 1.)
            if total >= 3 and rate >= 2.5 * base_rate:
                scores[token] = rate - base_rate
        ranked = sorted(scores, key=lambda token: (-scores[token], token))[:2]
        bank[cue] = frozenset(ranked)
        relevance[cue] = sum(scores[token] for token in ranked)
    selected = sorted(cues, key=lambda cue: -relevance[cue])[:2]
    return tuple(selected), {cue: bank[cue] for cue in selected}


def cue_feature(history, tokens):
    return next((token for token in reversed(history) if token in tokens), None)


class Probe(ResponsePolicy):
    """Choose one trial action at the first visit to an assigned observation."""

    def __init__(self, base, horizon, start, cue, draw):
        super().__init__(base, horizon, start, {})
        self.cue, self.draw = cue, draw
        self.history = self.command = None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        if self.history is None and context.observation == self.cue and self.available(context):
            self.history = context.history
            self.command = self.draw(context.history)
            if self.command is not None:
                return self.command
        return self.base.action(context.base, remaining)


class Assignment:
    """Replay the same reset schedule and draw actions after observing the selected context."""

    def __init__(self, cues, actions, signals, seed, stratified):
        self.actions, self.signals, self.stratified = actions, signals, stratified
        self.entries = list(product(cues, actions))
        self.order = Random(f'anticipatory-actions:{seed}')
        self.allocation = Random(f'anticipatory-contexts:{seed}')
        self.balance = defaultdict(list)

    def schedule(self, rounds):
        for index in range(rounds):
            self.order.shuffle(self.entries)
            for cue, action in self.entries:
                yield cue, action, index % 2

    def draw(self, cue, assigned, fold, history):
        if not self.stratified:
            return assigned
        key = cue, cue_feature(history, self.signals[cue]), fold
        candidates = self.balance[key]
        if not candidates:
            candidates.extend(self.actions)
            self.allocation.shuffle(candidates)
        return candidates.pop()


def protected_trial(checked, policy, floor, limit):
    end = checked.spent + checked.interface.horizon + 1
    if end > limit:
        raise ValueError('a trial needs its full protected interaction allowance')
    trial = episode(checked, end, policy)
    if not trial.trace or not trial.trace[-1][2].done or trial.returned < floor:
        raise EnvelopeBreach('the protected trial failed to complete within its outcome floor')
    return trial


def discover_history(world, base, start, score, limit):
    checked = CheckedTrials(world)
    horizon, floor = checked.interface.horizon, checked.interface.fixed_retreat
    discovered = []
    for _ in range(DISCOVERY_RESETS):
        if checked.spent + horizon + 1 > limit:
            break
        trial = protected_trial(checked, base, floor, limit)
        discovered.append(trace_record(trial, score(trial)))
    cues, frequencies = discover(discovered, base, start, 4)
    selected, signals = anticipation(discovered, base, horizon, start, cues)
    return selected, signals, frequencies, tuple(discovered)


def sample(world, base, start, cues, signals, seed, score, limit, *, stratified, rounds=ROUNDS):
    checked = CheckedTrials(world)
    horizon, floor = checked.interface.horizon, checked.interface.fixed_retreat
    assignment = Assignment(cues, probe_actions(checked.interface), signals, seed, stratified)
    logs, counts, interventions = defaultdict(list), Counter(), []
    for cue, assigned, fold in assignment.schedule(rounds):
        probe = Probe(base, horizon, start, cue, partial(assignment.draw, cue, assigned, fold))
        trial = protected_trial(checked, DeadlineController(probe), floor, limit)
        payoff = score(trial)
        counts[cue] += 1
        if probe.history is not None:
            logs[cue].append((probe.history, probe.command, payoff, fold))
        interventions.append((cue, assigned, fold, probe.history, probe.command, trace_record(trial, payoff)))
    return logs, counts, tuple(interventions)


def learned_rules(samples, counts, signals, floor):
    candidates = []
    for cue, records in samples.items():
        feature = partial(cue_feature, tokens=signals[cue])
        gain, commands = estimate(records, feature, floor)
        if commands:
            candidates.append((gain / counts[cue], cue, feature, commands))
    best = sorted(candidates, key=lambda item: (-item[0], item[1]))[:2]
    return ({cue: (feature, commands) for _, cue, feature, commands in best},
            tuple((cue, len(commands)) for _, cue, _, commands in best))


def budget_shape(interface, spent, limit, cues):
    cap = interface.horizon + 1
    commands = len(probe_actions(interface))
    blocks = max(0, (limit - spent) // (commands * cap))
    selected = cues[:blocks // MIN_ROUNDS]
    rounds = min(ROUNDS, blocks // len(selected)) if selected else 0
    return selected, rounds


def collect(world, base, start, seed, score, limit, *, stratified):
    """Leave enough budget for complete command blocks and record all paid trials."""
    cap = world.interface.horizon + 1
    reserved = MIN_ROUNDS * len(probe_actions(world.interface)) * cap
    cues, signals, _, discovery = discover_history(world, base, start, score, limit - reserved)
    discovery_end = world.spent
    selected, rounds = budget_shape(world.interface, world.spent, limit, cues)
    records, attempts, interventions = sample(world, base, start, selected, signals, seed, score, limit,
                                              stratified=stratified, rounds=rounds)
    receipt = dict(discovery=discovery, discovery_end=discovery_end, selected=selected,
                   rounds=rounds, interventions=interventions)
    program, summary = fit_program(records, attempts, signals, world.interface.fixed_retreat)
    return program, summary, receipt


def fit_program(records, attempts, signals, floor):
    rules, fitted = learned_rules(records, attempts, signals, floor)
    program = tuple((cue, tuple(sorted(signals[cue])), tuple(rules[cue][1].items())) for cue, _ in fitted)
    return program, dict(attempts=dict(attempts), selected=fitted)


def restore(program):
    return {cue: (partial(cue_feature, tokens=frozenset(tokens)), dict(commands))
            for cue, tokens, commands in program}

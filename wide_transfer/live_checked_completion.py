"""Nominate a checked completion using only authenticated online histories."""

from dataclasses import astuple
from random import Random
from statistics import mean

import numpy as np

from wide_transfer import evidence_selected_control as scope
from wide_transfer import merge_completion_development as merge
from wide_transfer import triangulation_public_structure_development as split
from wide_transfer.irreversible_graph_discovery_development import Chart, Shape, possible, select_probe


TAG = 'compiled_checked_completion'
DISCOVERY, MAX_FIT, NOMINATION = 16, 36, 6
MIN_GAIN = .80
FOLLOWUP_MERGE = (0, 2, 1, 0)


class Program:
    """Execute a frozen finite program and retreat when an observed edge disagrees."""

    guards, table = {}, {}

    def __init__(self, reference, idle, commands, begin, choose, evidence=True):
        self.representation, self.fallback = self, reference.fallback
        self.idle, self.commands, self.begin = idle, commands, begin
        self.choose, self.evidence = choose, evidence

    def word(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        return 0, (self.word(observation),), (), (), False

    def advance(self, context, action, observation):
        age, tape, program, expected, mismatch = context
        age += 1
        word = self.word(observation)
        if age <= self.begin:
            tape = (*tape, word)
        if age == self.begin:
            program, expected = self.choose(tape)
            mismatch = bool(expected and word != expected[0])
        step = age - self.begin
        if 0 < step < len(expected):
            mismatch |= word != expected[step] or action != self.commands[program[step - 1]]
        return age, tape, program, expected, mismatch

    def action(self, context, remaining, abort=False):
        age, _, plan, _, mismatch = context
        step = age - self.begin
        if abort:
            return self.fallback
        if mismatch:
            return self.fallback
        if 0 <= step < len(plan) and len(plan) - step < remaining:
            return self.commands[plan[step]]
        return self.idle


def charged(trials, reference, idle, commands, begin, choose, stage):
    controller = scope.base.DeadlineController(Program(reference, idle, commands, begin, choose))
    measured = trials.sample(controller, stage)
    if measured is None:
        return None
    trial, value = measured
    words, applied = scope.words_and_commands(trial, include_terminal=True)
    return words, applied, value


def work_window(records):
    if not records or any(not row or any(type(word) is not int for word in row) or len(set(row)) < 2 for row in records):
        return None
    markers = {split.work_start(row) for row in records}
    if len(markers) != 1:
        return None
    begin, = markers
    if begin < 8 or min(map(len, records)) - begin < 12:
        return None
    sizes = {len(split.arrivals(row[:begin + 1])) for row in records}
    return begin if len(sizes) == 1 and 4 <= next(iter(sizes)) <= 12 else None


def learn_geometry(trials, reference, idle, commands):
    initial, passive = min(4, DISCOVERY), []
    idle_actor = lambda _: ((), ())
    for _ in range(initial):
        sample = charged(trials, reference, idle, commands, 0, idle_actor, 'completion_reference')
        if sample is None:
            return None
        passive.append(sample[0])
    begin = work_window(passive)
    if begin is None:
        return None
    for _ in range(DISCOVERY - initial):
        sample = charged(trials, reference, idle, commands, 0, idle_actor, 'completion_reference')
        if sample is None:
            return None
        passive.append(sample[0])
    if work_window(passive) != begin:
        return None
    roots = tuple(row[begin] for row in passive)
    traces = tuple(split.arrivals(row[:begin + 1]) for row in passive)

    def probe(program):
        sample = charged(trials, reference, idle, commands, begin, lambda _: (program, ()), 'completion_geometry')
        return sample[0] if sample else None

    if len(set(roots)) > 1:
        models = tuple(merge.source_layouts(traces, roots))
        for plan in ((0,), (1,), (2,), FOLLOWUP_MERGE):
            if not models:
                return None
            words = probe(plan)
            if words is None or len(words) <= begin + len(plan):
                return None
            observed = split.arrivals(words[:begin + 1])
            end = words[begin:begin + len(plan) + 1]
            models = tuple(model for model in models if (weights := model.preview.decode(observed)) is not None
                           and merge.forecast(model, weights, plan) == end)
        return ('merge', begin, models) if models else None

    logs, arrivals = [], list(traces)
    for action in range(3):
        words = probe((action,))
        if words is None or len(words) <= begin + 1:
            return None
        logs.append(((action,), words[begin:begin + 2]))
        arrivals.append(split.arrivals(words[:begin + 1]))
    models = tuple(possible(logs, split.MODULI))
    available = list(split.PLAN_LIBRARY)
    for _ in range(3):
        if len({shape for shape, _ in models}) <= 1:
            break
        plan = select_probe(models, available, None, 'composition')
        words = probe(plan)
        if words is None or len(words) <= begin + len(plan):
            return None
        logs.append((plan, words[begin:begin + len(plan) + 1]))
        arrivals.append(split.arrivals(words[:begin + 1]))
        models = tuple(possible(logs, split.MODULI))
        available.remove(plan)
    representations = tuple(split.admissible(arrivals, models))
    return ('split', begin, representations) if len({rep.shape for rep in representations}) == 1 else None


def predictions(kind, geometry, tape, choose):
    observed, root = split.arrivals(tape), tape[-1]
    if kind == 'merge':
        point = merge.aligned(geometry, observed, root)
        if point is None:
            return (), (), None
        weights, binding = point
        scores = merge.scores(weights)
        index = choose(scores)
        if index is None:
            return (), (), None
        plan = tuple(binding.index(action) for action in merge.programs(len(weights))[index])
        expected = {merge.forecast(model, weights, plan)[:-1] for model in geometry if model.binding == binding}
    else:
        shape = geometry[0].shape
        weights = split.common_weights(geometry, observed)
        if weights is None:
            return (), (), None
        trees, plans = split.catalogue(shape)
        scores = split.predicted_scores(trees, weights)
        index = choose(scores)
        if index is None:
            return (), (), None
        plan = plans[index]
        expected = split.interval_predictions(shape, geometry, plan)
    if len(expected) != 1 or next(iter(expected))[0] != root:
        return (), (), None
    return plan, expected.pop(), scores[:, index]


def encoded_rules(kind, begin, idle, commands, geometry, versions, payoff_scale):
    serialized = tuple(astuple(model) for model in geometry)
    payload = begin, idle, commands, serialized, tuple(np.flatnonzero(versions).tolist()), payoff_scale
    return (((TAG, kind, payload), ()),)


def decode_geometry(kind, records):
    if kind == 'merge':
        return tuple(merge.Layout(merge.Preview(*preview), radix, mask, origin, tuple(binding))
                     for preview, radix, mask, origin, binding in records)
    return tuple(split.Representation(Shape(n, stack, right, tuple(binding)), Chart(*chart), stride, start)
                 for (n, stack, right, binding), chart, stride, start in records)


def restore(reference, _horizon, rules, *, evidence=False):
    _, kind, (begin, idle, commands, parameters, versions, _) = rules[0][0]
    geometry = decode_geometry(kind, parameters)

    def choose(tape):
        def robust(scores):
            lower = scores[list(versions)].min(axis=0)
            best = int(lower.argmax())
            return best if lower[best] >= .02 else None

        plan, outcomes, _ = predictions(kind, geometry, tape, robust)
        return plan, outcomes

    return scope.base.DeadlineController(Program(reference, idle, tuple(commands), begin, choose, evidence))


def matches(controller, trial):
    words, applied = scope.words_and_commands(trial, include_terminal=True)
    start = controller.begin
    if len(words) <= start:
        return False
    plan, expected = controller.choose(words[:start + 1])
    stop = start + len(plan)
    return (bool(plan) and len(words) > stop and words[start:stop] == expected
            and applied[start:stop] == tuple(controller.commands[action] for action in plan))


def recheck(trials, reference, rules, commands):
    previous = rules[0][0][2]
    if not set(previous[2]) <= set(commands) or not trials.clean or trials.available() < NOMINATION:
        return ()
    candidate = restore(reference, trials.span - 1, rules, evidence=True)
    confirmation = trials.gather(candidate, NOMINATION, 'completion_archive_check')
    if len(confirmation) != NOMINATION or not all(matches(candidate.base, trial) for trial, _ in confirmation):
        return ()
    return rules if mean(value - trials.floor for _, value in confirmation) >= .90 * previous[-1] else ()


def nominate(trials, reference, commands, idle, seed):
    active = tuple(command for command in commands if command != idle)
    if len(active) != 3 or not trials.clean or trials.available() < DISCOVERY + 6 + MAX_FIT + NOMINATION:
        return (), 'insufficient_evidence'
    layout = learn_geometry(trials, reference, idle, active)
    if layout is None:
        return (), 'unresolved_geometry'
    kind, begin, geometry = layout
    size = len(merge.OBJECTIVES) if kind == 'merge' else len(split.MODELS)
    members = np.ones(size, dtype=bool)
    low, high = np.zeros(size), np.full(size, 1. - trials.floor)
    rng = Random(seed)
    for _ in range(MAX_FIT):
        selected = []

        def informative(scores):
            widths = np.ptp(scores[members], axis=0)
            return int(widths.argmax()) if widths.max() > 1e-8 else rng.randrange(len(widths))

        def choose(tape):
            plan, expected, scores = predictions(kind, geometry, tape, informative)
            selected.append((expected, scores))
            return plan, expected

        observed = charged(trials, reference, idle, active, begin, choose, 'completion_terminal_fit')
        if observed is None or len(selected) != 1:
            return (), 'incomplete_terminal_fit'
        expected, forecast = selected[0]
        words, _, payoff = observed
        if forecast is None or words[begin:begin + len(expected)] != expected:
            return (), 'unsupported_terminal_trace'
        members = split.update_payoff_scale(low, high, members, forecast, payoff - trials.floor)
        if not members.any():
            return (), 'falsified_terminal_fit'
        if kind == 'split':
            relation = {item for item, retained in zip(split.TERMINAL_RELATIONS, members, strict=True) if retained}
            if len(relation) == 1:
                break
    payoff_scale = float(high[members].max())
    rules = encoded_rules(kind, begin, idle, active, geometry, members, payoff_scale)
    candidate = restore(reference, trials.span - 1, rules, evidence=True)
    confirmation = trials.gather(candidate, NOMINATION, 'completion_nomination')
    if (len(confirmation) == NOMINATION and all(matches(candidate.base, trial) for trial, _ in confirmation)
            and mean(value - trials.floor for _, value in confirmation) >= MIN_GAIN * payoff_scale):
        return rules, 'candidate'
    return (), 'insufficient_gain'

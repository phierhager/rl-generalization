"""Plan terminal queries when a cue identifies an effect but its successor is uncertain."""

from collections import Counter

import numpy as np

from wide_transfer import terminal_outcome_steering as structure


MISSING = -1
ASSIGNMENT_CREDIT = 4.
STAY, LOWER = 'imputed_stay', 'lower_continuation'
MODES = STAY, LOWER


def fit(records, commands, idle, quota=structure.SCOUTS):
    if len(records) != quota or not all(records) or len({len(path) for path in records}) != 1:
        return (), dict(model='incomplete_records')
    if idle not in commands or any(type(token) is not int or token < 0 for path in records
                                   for _, old, _, new in path for token in (old, new)):
        return (), dict(model='unsupported_interface')
    first, second = ([step for path in records[index::2] for step in path] for index in (0, 1))
    width = structure.projected_width(first, second, idle)
    if width is None:
        return (), dict(model='projection_unverified')
    states = 1+max(max(old, new)//width for _, old, _, new in first)
    if (not structure.MIN_STATE_COUNT <= states <= structure.MAX_STATE_COUNT
            or any(max(old, new)//width >= states for _, old, _, new in second)):
        return (), dict(model='state_range_unverified', width=width)
    left, right = (structure.command_effects(group, width, commands) for group in (first, second))
    controls = []
    for label, (command, samples) in sorted(left.items()):
        if right.get(label, (None,))[0] != command:
            continue
        transitions = {}
        for _, before, after in samples+right[label][1]:
            if transitions.setdefault(before, after) != after:
                return (), dict(model='inconsistent_effect', width=width, states=states)
        table = tuple(transitions.get(state, MISSING) for state in range(states))
        controls.append((label, command, table))
    if len(controls) < 2:
        return (), dict(model='insufficient_directions', width=width, states=states)

    calendar = tuple(tuple(sorted(Counter(step[1] % width for step in history).items()))
                     for history in zip(*records, strict=True))
    known = sum(value != MISSING for _, _, table in controls for value in table)
    return (width, states, idle, tuple(controls), calendar), dict(
        model='validated', width=width, states=states, controls=len(controls), known_effects=known,
        unknown_effects=len(controls)*states-known,
    )


def schedule(model, target, mode):
    _, states, _, controls, calendar = model
    if mode not in MODES or not 0 <= target < states:
        raise ValueError('select a checked terminal target and continuation rule')
    values = np.zeros(states)
    values[target] = 1.
    schedule = []
    arrivals = Counter()
    for counts in calendar:
        total = sum(count for _, count in counts)
        arrivals.update({cue: count/total for cue, count in counts})
    credit = {cue: ASSIGNMENT_CREDIT/(len(controls)*max(1., arrivals[cue])) for cue, _, _ in controls}
    tables = tuple((cue, command, np.asarray(table)) for cue, command, table in controls)
    state_ids = np.arange(states)
    for row in reversed(calendar):
        counts = dict(row)
        needed = sum(counts.values())
        moves, following = {}, values.copy()
        missing = values.min()
        for cue, command, mapping in tables:
            verified = mapping != MISSING
            gain = credit[cue]*(mapping != state_ids)
            if mode == STAY:
                alternative = np.where(verified, values[mapping]+gain, values)
            else:
                alternative = np.where(verified, values[mapping], missing)+gain
            moves[cue] = command, tuple(alternative > values)
            following += np.maximum(alternative-values, 0.)*counts.get(cue, 0)/needed
        values = following
        schedule.append(moves)
    return tuple(reversed(schedule))


def target_interval(model, target, decisions):
    """Propagate missing successor uncertainty through the fixed feedback rule."""
    _, states, _, controls, calendar = model
    lower, upper = np.zeros(states), np.zeros(states)
    lower[target] = upper[target] = 1.
    mappings = {cue: np.asarray(mapping) for cue, _, mapping in controls}
    for counts, policy in reversed(tuple(zip(calendar, decisions, strict=True))):
        total = sum(count for _, count in counts)
        left, right = lower.copy(), upper.copy()
        for cue, count in counts:
            if cue not in policy:
                continue
            mapping = mappings[cue]
            known = mapping != MISSING
            chosen = policy[cue][1]
            worst = np.where(known, lower[mapping], lower.min())
            best = np.where(known, upper[mapping], upper.max())
            left += count/total*np.where(chosen, worst-lower, 0.)
            right += count/total*np.where(chosen, best-upper, 0.)
        lower, upper = left, right
    return np.clip(lower, 0., 1.), np.clip(upper, 0., 1.)


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, specification, evidence):
        model, target, mode = specification
        self.representation = self
        self.fallback, self.evidence = reference.fallback, evidence
        self.width, self.states, self.idle = model[:3]
        self.controls = schedule(model, target, mode)

    def start(self, observation):
        return 0, observation[0] if self.evidence else observation

    def advance(self, context, _action, observation):
        return context[0]+1, observation[0] if self.evidence else observation

    def action(self, context, _remaining, abort=False):
        if abort:
            return self.fallback
        time, word = context
        if time < len(self.controls) and type(word) is int and 0 <= word < self.states*self.width:
            state, cue = divmod(word, self.width)
            choice = self.controls[time].get(cue)
            if choice is not None and choice[1][state]:
                return choice[0]
        return self.idle

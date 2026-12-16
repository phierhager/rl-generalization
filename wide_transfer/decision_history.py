"""Learn protected changes at observed entries from randomized local continuations."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import product
from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import DISCOVERY, MAX_COMMANDS, MIN_GAIN, resolved, trace_record
from wide_transfer.feedback_cue_ranking import observed_entries
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


MEMORY = 3
METHODS = ('current_observation', 'shuffled_history', 'observed_history')
MAX_CUES, ROUNDS, MAX_RESPONSES = 4, 10, 2
MIN_ROUNDS = 4


@dataclass(frozen=True)
class Context:
    base: object
    age: int
    observation: int
    history: tuple
    enacted: frozenset
    last_command: int | None


class ResponsePolicy:
    """Use the incumbent until an observed entry supplies a fitted decision."""

    def __init__(self, base, horizon, start, rules):
        self.base, self.horizon, self.first, self.rules = base, horizon, start, rules
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return Context(self.base.representation.start(observation), 0, observation, (), frozenset(), None)

    def available(self, context):
        return (self.first <= context.age < self.horizon - 1 and bool(context.history)
                and context.observation != context.history[-1] and resolved(self.base, context.base, context.age))

    def decision(self, context):
        rule = self.rules.get(context.observation)
        if rule is None or not self.available(context) or len(context.enacted) >= MAX_RESPONSES:
            return None
        feature, commands = rule
        key = context.observation, feature(context.history)
        command = commands.get(key[1])
        if key not in context.enacted and command is not None:
            return key, command
        return None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        decision = self.decision(context)
        return self.base.action(context.base, remaining) if decision is None else decision[1]

    def advance(self, context, command, observation):
        decision = self.decision(context)
        changed = decision is not None and command == decision[1]
        return Context(self.base.representation.advance(context.base, command, observation), context.age + 1,
                       observation, (*context.history, context.observation)[-MEMORY:],
                       context.enacted | {decision[0]} if changed else context.enacted,
                       command if changed else context.last_command)


def no_memory(_history):
    return None


def history_role(proposal, context, action, evidence):
    decision = proposal.base.decision(context)
    if decision is not None and decision[1] == action:
        return decision[0], action, evidence, context.last_command
    return None


def earlier(history, lag):
    return history[-lag] if len(history) >= lag else None


def uncommon(history, frequencies):
    return min(history, key=lambda token: (frequencies[token], token)) if history else None


def first_history(policy, trial, cue):
    context = policy.start(trial.observation)
    for _, action, outcome in trial.trace:
        if context.observation == cue and policy.available(context):
            return context.history
        context = policy.advance(context, action, outcome.observation)
    return None


def probe_actions(interface):
    return (None, *sorted(set(interface.protected) - {interface.fallback})[:MAX_COMMANDS])


def discover(initial, base, start, capacity):
    counts, rank = observed_entries(initial, base, start)
    cues = tuple(cue for cue in rank if counts[cue] >= 3)[:capacity]
    frequencies = Counter(token for observation, trace, _ in initial for token in (observation, *(step[2][0] for step in trace)))
    return cues, frequencies


def collect(world, base, start, seed, score, *, limit=TOTAL, floor=None, receipt=None):
    checked, horizon = CheckedTrials(world), world.interface.horizon
    floor = world.interface.fixed_retreat if floor is None else floor
    actions = probe_actions(world.interface)
    budget = (limit - world.spent) // (horizon + 1) - DISCOVERY
    capacity = min(MAX_CUES, budget // (MIN_ROUNDS * len(actions)))
    if capacity < 1:
        return {}, {}, Counter(), world.spent

    def observe(policy):
        trial = episode(checked, limit, policy)
        value = score(trial)
        if (world.blocked or not trial.trace or not trial.trace[-1][2].done
                or trial.returned < floor or not 0 <= value <= 1):
            raise EnvelopeBreach('incomplete or unprotected history-probe outcome')
        return trial, value

    initial = tuple(trace_record(*observe(base)) for _ in range(DISCOVERY))
    cues, frequencies = discover(initial, base, start, capacity)
    encoded = {}
    for cue, action in product(cues, actions):
        rules = {} if action is None else {cue: (no_memory, {None: action})}
        encoded[cue, action] = ResponsePolicy(base, horizon, start, rules)
    records, attempts = defaultdict(list), Counter()
    rng = Random(f'observed-history:{seed}')
    cells = list(encoded)
    rounds = min(ROUNDS, budget // len(cells)) if cells else 0
    ledger = []
    for round_index in range(rounds):
        rng.shuffle(cells)
        for cue, action in cells:
            policy = encoded[cue, action]
            trial, value = observe(DeadlineController(policy))
            history = first_history(policy, trial, cue)
            attempts[cue] += 1
            if receipt is not None:
                ledger.append((cue, action, history, value, len(trial.trace) + 1))
            if history is not None:
                records[cue].append((history, action, value, round_index % 2))
    if receipt is not None:
        receipt.update(discovery=initial, interventions=tuple(ledger))
    return records, attempts, frequencies, world.spent


def estimate(records, feature, floor):
    groups = defaultdict(lambda: defaultdict(lambda: ([], [])))
    for history, action, gain, fold in records:
        groups[feature(history)][action][fold].append(gain)
    value, commands = 0., {}
    for role, by_action in groups.items():
        baseline = by_action.get(None, ((), ()))
        if min(map(len, baseline)) < 2:
            continue
        gains = {}
        for action, samples in by_action.items():
            if action is None or min(map(len, samples)) < 2 or min(map(min, samples)) < floor:
                continue
            gain = min(mean(left) - mean(right) for left, right in zip(samples, baseline, strict=True))
            if gain > MIN_GAIN:
                gains[action] = gain
        if gains:
            action = max(sorted(gains), key=gains.get)
            commands[role] = action
            value += gains[action] * sum(sum(map(len, samples)) for samples in by_action.values())
    return value, commands


def shuffle(records, rng):
    output = []
    for fold in (0, 1):
        group = [row for row in records if row[3] == fold]
        histories = [row[0] for row in group]
        rng.shuffle(histories)
        output.extend((history, *row[1:]) for history, row in zip(histories, group, strict=True))
    return output


def feature_bank(frequencies):
    return {
        'current': no_memory,
        **{f'lag_{lag}': partial(earlier, lag=lag) for lag in range(1, MEMORY + 1)},
        'uncommon': partial(uncommon, frequencies=frequencies),
    }


def fit(records, counts, frequencies, floor, seed, method):
    if method not in METHODS:
        raise ValueError('choose a known observation history comparison')
    features = feature_bank(frequencies)
    if method == METHODS[0]:
        features = {'current': features['current']}
    candidates = []
    rng = Random(f'observed-history-shuffle:{seed}')
    for cue, samples in records.items():
        if method == METHODS[1]:
            samples = shuffle(samples, rng)
        scored = []
        for name, feature in features.items():
            value, commands = estimate(samples, feature, floor)
            if commands:
                scored.append((value / counts[cue], name, feature, commands))
        if scored:
            value, name, feature, commands = max(scored, key=lambda item: item[0])
            candidates.append((value, cue, name, feature, commands))
    best = sorted(candidates, key=lambda item: (-item[0], item[1]))[:MAX_CUES // 2]
    return ({cue: (feature, commands) for _, cue, _, feature, commands in best},
            tuple((cue, name, len(commands)) for _, cue, name, _, commands in best))


def recipe(rules, selected, frequencies):
    readouts = tuple(sorted(frequencies.items())) if any(name == 'uncommon' for _, name, _ in selected) else ()
    return readouts, tuple((cue, name, tuple(rules[cue][1].items())) for cue, name, _ in selected)


def restore(base, horizon, start, fitted):
    frequencies, entries = fitted
    features = feature_bank(Counter(dict(frequencies)))
    rules = {cue: (features[name], dict(commands)) for cue, name, commands in entries}
    return DeadlineController(ResponsePolicy(base, horizon, start, rules))

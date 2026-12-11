"""Learn when to execute a repair command from public event histories."""

from collections import defaultdict
from dataclasses import dataclass
from statistics import mean

from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recourse_substitute import compile_program as compile_previous
from wide_transfer.relative_monitor_transfer import checked_return


ARMS = ('scheduled_repair', 'event_timed_repair')
EVENT = 'public_event'
DISCOVERY_EPISODES = 6
SCREEN_EPISODES = 6
CHALLENGE_EPISODES = 6
MAX_PATTERNS = 3
MINIMUM_OCCURRENCES = 3
MINIMUM_LIFT = .02
RESERVE = DISCOVERY_EPISODES + (MAX_PATTERNS + 1) * SCREEN_EPISODES + CHALLENGE_EPISODES


@dataclass(frozen=True)
class Context:
    prefix: object
    reference: object
    age: int
    previous: int | None
    observation: int
    deviations: frozenset
    used: bool


class EventDecision:
    """Move the final intervention to the first matching public transition."""

    def __init__(self, reference, plan, rule, horizon):
        self.reference, self.prefix = reference, controller(reference, plan[:-1])
        self.horizon = horizon
        _, self.default, choices = plan[-1]
        self.choices = dict(choices)
        _, self.first, self.last, self.kind, self.token = rule
        self.fallback = reference.fallback
        self.guards, self.table, self.representation = {}, {}, self

    def start(self, observation):
        return Context(self.prefix.representation.start(observation), self.reference.representation.start(observation),
                       0, None, observation, frozenset(), False)

    def matches(self, context):
        if (context.used or not self.first <= context.age <= self.last
                or context.previous is None or context.previous == context.observation):
            return False
        reading = context.observation if self.kind == 'enter' else context.previous
        return reading == self.token

    def replacement(self, context, remaining):
        if not self.matches(context):
            return None
        action = self.choices.get(context.observation, self.default)
        reference = self.reference.action(context.reference, remaining)
        return action if action is not None and action != reference and action not in context.deviations else None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        changed = self.replacement(context, remaining)
        return self.prefix.action(context.prefix, remaining) if changed is None else changed

    def advance(self, context, action, observation):
        prefix = self.prefix.representation.advance(context.prefix, action, observation)
        before = self.reference.action(context.reference, self.horizon - context.age)
        reference = self.reference.representation.advance(context.reference, action, observation)
        deviations = context.deviations | {action} if action != before else context.deviations
        return Context(prefix, reference, context.age + 1, context.observation, observation, deviations,
                       context.used or self.matches(context))


def event_program(program):
    return program is not None and program[1] is not None and program[1][0] == EVENT


def compile_program(reference, program, horizon):
    if not event_program(program):
        return compile_previous(reference, program)
    return DeadlineController(EventDecision(reference, *program, horizon))


def search_window(program, horizon):
    if program is None or program[1] is not None or len(program[0]) < 2:
        return None
    before, slot = (decision[0] for decision in program[0][-2:])
    return before + 1, min(horizon - 2, slot + horizon // 4)


def nominate(paths, bounds, slot):
    """Find frequent first arrivals or departures without using latent event labels."""
    first, last = bounds
    distances = defaultdict(list)
    for path in paths:
        found = {}
        for age in range(first, min(last + 1, len(path))):
            before, after = path[age - 1:age + 1]
            if before != after:
                for marker in (('enter', after), ('leave', before)):
                    found.setdefault(marker, abs(age - slot))
        for marker, distance in found.items():
            distances[marker].append(distance)
    ranked = [marker for marker, values in distances.items() if len(values) >= MINIMUM_OCCURRENCES]
    return tuple(sorted(ranked, key=lambda marker: (-len(distances[marker]), mean(distances[marker]), marker))[:MAX_PATTERNS])


def executed(policy, trial):
    context = policy.start(trial.observation)
    for remaining, action, outcome in trial.trace:
        if policy.replacement(context, remaining) == action:
            return True
        context = policy.advance(context, action, outcome.observation)
    return False


def best_alternative(baseline, candidates, exposures, floor):
    if not baseline:
        return None
    reference = mean(baseline)
    viable = {index: mean(values) for index, (values, count) in enumerate(zip(candidates, exposures, strict=True))
              if count >= MINIMUM_OCCURRENCES and min(values) >= floor and mean(values) > reference + MINIMUM_LIFT}
    return max(viable, key=viable.get, default=None)


def collect(window, reference, program, floor, score):
    horizon = window.interface.horizon
    span = search_window(program, horizon)
    if span is None or window.spent + RESERVE * window.cap > window.deadline:
        return None
    start = window.spent
    plan = program[0]
    prefix = controller(reference, plan[:-1])
    paths = []
    for _ in range(DISCOVERY_EPISODES):
        trial, _ = checked_return(window, prefix, floor, score, True)
        paths.append((trial.observation, *(outcome.observation for _, _, outcome in trial.trace[:-1])) if trial.trace else ())
    patterns = nominate(paths, span, plan[-1][0])
    baseline, branches, exposures, challenged = [], [], [], []
    winner = None
    if patterns:
        nominal = compile_previous(reference, program)
        baseline = [checked_return(window, nominal, floor, score, True)[1] for _ in range(SCREEN_EPISODES)]
        options = [compile_program(reference, (plan, (EVENT, *span, *pattern)), horizon) for pattern in patterns]
        for option in options:
            outcomes = [checked_return(window, option, floor, score, True) for _ in range(SCREEN_EPISODES)]
            branches.append([value for _, value in outcomes])
            exposures.append(sum(executed(option.base, trial) for trial, _ in outcomes))
        winner = best_alternative(baseline, branches, exposures, floor)
        if winner is not None:
            window.environment.set_challenge(True)
            try:
                challenged = [checked_return(window, options[winner], floor, score, True)[1] for _ in range(CHALLENGE_EPISODES)]
            finally:
                window.environment.set_challenge(False)
    return dict(window=span, paths=paths, patterns=patterns, baseline=baseline, branches=branches, exposures=exposures,
                winner=winner, challenged=challenged, interactions=window.spent - start)


def select(program, evidence, arm, floor):
    if arm not in ARMS:
        raise ValueError('use a registered event timing arm')
    if (arm == ARMS[1] and evidence is not None and evidence['winner'] is not None
            and len(evidence['challenged']) == CHALLENGE_EPISODES and min(evidence['challenged']) >= floor):
        return program[0], (EVENT, *evidence['window'], *evidence['patterns'][evidence['winner']])
    return program

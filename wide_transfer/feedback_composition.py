"""Fit and compare observable corrections after a predecessor policy's final edit."""

from collections import Counter
from dataclasses import dataclass
from random import Random
from statistics import mean

from online_study.worlds import Outcome
from wide_transfer.core import Trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import EventDecision, compile_program as compile_previous
from wide_transfer.relative_monitor_transfer import checked_return
from wide_transfer.trajectory_screen_development import follows


ARMS = ('single_followup', 'composed_followup')
FOLLOWUP = 'followup'
DISCOVERY = 6
ROUNDS = 4
COMPARISON = 6
CHALLENGE = 6
MIN_MATCHES = 3
MIN_GAIN = .02
MAX_CUES = 2
MAX_COMMANDS = 4
RESERVE = DISCOVERY + ROUNDS * (1 + MAX_CUES * MAX_COMMANDS) + 3 * COMPARISON + 2 * CHALLENGE


@dataclass(frozen=True)
class Context:
    base: object
    age: int
    observation: int
    prior: int | None
    used: frozenset


class FollowupDecision:
    """Keep the predecessor's commands and respond once to each fitted cue."""

    def __init__(self, base, start, rules, horizon):
        self.base, self.first, self.rules, self.horizon = base, start, dict(rules), horizon
        self.fallback, self.representation = base.fallback, self
        self.guards, self.table = {}, {}

    def start(self, observation):
        return Context(self.base.representation.start(observation), 0, observation, None, frozenset())

    def replacement(self, context, remaining):
        if (remaining <= 1 or context.age < self.first or context.prior is None or context.prior == context.observation
                or context.observation in context.used or not resolved(self.base, context.base, context.age)):
            return None
        command = self.rules.get(context.observation)
        return command if command != self.base.action(context.base, remaining) else None

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        replacement = self.replacement(context, remaining)
        return self.base.action(context.base, remaining) if replacement is None else replacement

    def advance(self, context, action, observation):
        replacement = self.replacement(context, self.horizon - context.age)
        used = context.used | {context.observation} if replacement == action else context.used
        past = self.base.representation.advance(context.base, action, observation)
        return Context(past, context.age + 1, observation, context.observation, used)


def followup_program(program):
    return program is not None and program[1] is not None and program[1][0] == FOLLOWUP


def compile_program(reference, program, horizon):
    if not followup_program(program):
        return compile_previous(reference, program, horizon)
    _, (_, _, start, rules) = program
    base = compile_previous(reference, predecessor(program), horizon)
    return DeadlineController(FollowupDecision(base, start, rules, horizon))


def predecessor(program):
    return (program[0], program[1][1]) if followup_program(program) else program


def append(program, start, rules):
    return (program[0], (FOLLOWUP, program[1], start, tuple(rules))) if rules else program


def cutoff(program):
    return program[0][-1][0] + 1


def resolved(base, context, age):
    timed = base.base
    return not isinstance(timed, EventDecision) or context.used or age > timed.last


def trace_record(trial, raw):
    return (trial.observation, tuple((remaining, command, tuple(outcome)) for remaining, command, outcome in trial.trace), raw)


def restore_trial(record):
    initial, steps, _ = record
    trace = [(remaining, action, Outcome(*outcome)) for remaining, action, outcome in steps]
    return Trial(0, initial, trace, sum(outcome.reward for _, _, outcome in trace), None)


def nominate(discovery, base, start):
    counts, visits = Counter(), Counter()
    for initial, steps, _ in discovery:
        context, previous, reading = base.representation.start(initial), initial, initial
        found = set()
        for age, (remaining, command, outcome) in enumerate(steps):
            if age >= start and remaining > 1 and resolved(base, context, age):
                visits[reading] += 1
                if reading != previous:
                    found.add(reading)
            previous, reading = reading, outcome[0]
            context = base.representation.advance(context, command, reading)
        counts.update(found)
    candidates = (token for token, count in counts.items() if count >= MIN_MATCHES)
    return tuple(sorted(candidates, key=lambda token: (-counts[token], visits[token], token))[:MAX_CUES])


def assignments(width, rounds, seed):
    rng = Random(seed)
    order = []
    for _ in range(rounds):
        block = list(range(width))
        rng.shuffle(block)
        order.extend(block)
    return tuple(order)


def screen(policies, log, center):
    totals, exposures, minima = [0.] * len(policies), [0] * len(policies), [1.] * len(policies)
    for assigned, record in log:
        trial, value = restore_trial(record), record[-1]
        matches = tuple(follows(policy, trial) for policy in policies)
        if not matches[assigned]:
            raise ValueError('a logged controller must reproduce its own protected trace')
        weight = len(policies) / sum(matches)
        base = matches[0]
        for index, matched in enumerate(matches):
            totals[index] += weight * (matched - base) * (value - center)
            if matched:
                minima[index] = min(minima[index], value)
                exposures[index] += not base
    return dict(gains=tuple(total / len(log) if log else 0. for total in totals),
                exposures=tuple(exposures), minima=tuple(minima))


def choose(options, estimates, floor):
    best = {}
    for index, (cue, command) in enumerate(options, 1):
        gain = estimates['gains'][index]
        eligible = estimates['exposures'][index] >= MIN_MATCHES and estimates['minima'][index] >= floor and gain > MIN_GAIN
        if eligible and (cue not in best or gain > best[cue][0]):
            best[cue] = gain, command
    ordered = sorted(best.items(), key=lambda item: (-item[1][0], item[0]))
    return tuple((cue, command) for cue, (_, command) in ordered)


def select(parent, evidence, arm, floor):
    if arm not in ARMS:
        raise ValueError('use a registered feedback composition arm')
    if evidence is None or not evidence['corrections']:
        return parent
    window, options, comparison, challenge = (evidence[key] for key in ('start', 'corrections', 'comparison', 'challenge'))
    baseline, single, *combined = comparison
    safe_single = min(single) >= floor and min(challenge[0]) >= floor
    if not safe_single or mean(single) <= mean(baseline) + MIN_GAIN:
        return parent
    if (arm == ARMS[1] and combined and min(combined[0]) >= floor and min(challenge[1]) >= floor
            and mean(combined[0]) > mean(single) + MIN_GAIN):
        return append(parent, window, options)
    return append(parent, window, options[:1])


def collect(window, reference, parent, seed, floor, score):
    horizon = window.interface.horizon
    if parent is None or cutoff(parent) >= horizon - 1 or window.spent + RESERVE * window.cap > window.deadline:
        return None
    start, before = cutoff(parent), window.spent

    def observe(policy):
        trial, raw = checked_return(window, policy, floor, score, True)
        return trace_record(trial, raw)

    base = compile_program(reference, parent, horizon)
    discovery = tuple(observe(base) for _ in range(DISCOVERY))
    cues = nominate(discovery, base, start)
    available = sorted(set(window.interface.protected) - {window.interface.fallback})[:MAX_COMMANDS]
    options = tuple((cue, command) for cue in cues for command in available)
    policies = (base, *(compile_program(reference, append(parent, start, (option,)), horizon) for option in options))
    order = assignments(len(policies), ROUNDS, f'feedback-screen:{seed}') if options else ()
    log = tuple((index, observe(policies[index])) for index in order)
    estimates = screen(policies, log, mean(record[-1] for record in discovery))
    corrections = choose(options, estimates, floor)
    comparison, challenge = [], []
    if corrections:
        single = compile_program(reference, append(parent, start, corrections[:1]), horizon)
        trials = (base, single)
        if len(corrections) == MAX_CUES:
            trials += (compile_program(reference, append(parent, start, corrections), horizon),)
        comparison = [[] for _ in trials]
        for index in assignments(len(trials), COMPARISON, f'feedback-confirm:{seed}'):
            comparison[index].append(checked_return(window, trials[index], floor, score, True)[1])
        window.environment.set_challenge(True)
        try:
            challenge = [[checked_return(window, policy, floor, score, True)[1] for _ in range(CHALLENGE)]
                         for policy in trials[1:]]
        finally:
            window.environment.set_challenge(False)
    return dict(start=start, discovery=discovery, cues=cues, options=options, log=log, estimates=estimates,
                corrections=corrections, comparison=comparison, challenge=challenge, interactions=window.spent - before)

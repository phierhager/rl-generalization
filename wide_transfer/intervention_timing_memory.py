"""Discover whether a public reply's latency supports a later decision."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import groupby
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


SCOUTS, PROBES, CHECKS, SCREENS = 12, 6, 5, 24
PRESENCE, TIMING = 'reply_presence', 'response_latency'


def token(observation):
    return observation[0] if isinstance(observation, tuple) else observation


def readings(trial):
    return (token(trial.observation), *(token(outcome.observation) for _, _, outcome in trial.trace[:-1]))


def roles(histories):
    pooled = Counter(word for history in histories for word in history)
    if len(histories) != SCOUTS or len(pooled) != 3:
        return None
    idle, count = pooled.most_common(1)[0]
    if 2*count <= pooled.total():
        return None
    streams = [tuple(word for word, _ in groupby(w for w in trace if w != idle)) for trace in histories]
    first = streams[0]
    if len(first) < 4 or len(first) % 2 or first != first[:2] * (len(first)//2):
        return None
    if any(trace != first for trace in streams):
        return None
    return idle, *first[:2]


@dataclass(frozen=True)
class Response:
    idle: int
    query: int
    commitment: int
    reply: int
    command: int
    split: float
    minimum: int
    maximum: int


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, spec, choices=(), mode=TIMING):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.spec, self.choices, self.mode = spec, choices, mode

    def start(self, observation):
        reading = token(observation)
        return 0, reading, None, None, self.reference.representation.start(reading)

    def advance(self, state, action, observation):
        age, reading, issued, delay, reference = state
        if reading == self.spec.query and action == self.spec.command and issued is None:
            issued = age
        if reading == self.spec.commitment:
            issued, delay = None, None
        next_reading = token(observation)
        if next_reading == self.spec.reply and issued is not None:
            delay = age + 1 - issued
        return age + 1, next_reading, issued, delay, self.reference.representation.advance(reference, action, next_reading)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        _, reading, issued, delay, reference = state
        if reading == self.spec.query and issued is None and self.spec.command != self.fallback:
            return self.spec.command
        if (reading == self.spec.commitment and delay is not None
                and self.spec.minimum <= delay <= self.spec.maximum and self.choices):
            direction = self.mode == TIMING and delay > self.spec.split
            return self.choices[int(direction)]
        return self.reference.action(reference, remaining)


def measured_latencies(trial, known, command):
    _, query, commitment = known
    issued = None
    reports = []
    for age, (reading, (_, action, _)) in enumerate(zip(readings(trial), trial.trace, strict=True)):
        if reading == query and action == command and issued is None:
            issued = age
        elif reading == commitment:
            issued = None
        elif reading not in known and issued is not None:
            reports.append((reading, age-issued))
    return tuple(reports)


def choose_response(known, probes):
    results = []
    for command, reports in probes.items():
        counts = Counter(word for record in reports for word, _ in record)
        if not counts:
            continue
        reply, occurrences = counts.most_common(1)[0]
        if occurrences < 8 or any(any(word == reply for word, _ in record)
                                 for other, histories in probes.items() if other != command for record in histories):
            continue
        latencies = sorted(delay for history in reports for word, delay in history if word == reply)
        splits = [(latencies[i] - latencies[i-1], i) for i in range(4, len(latencies)-3)]
        gap, index = max(splits, default=(0, 0))
        if gap < 2:
            continue
        results.append(Response(*known, reply, command, (latencies[index-1] + latencies[index])/2.,
                                latencies[0], latencies[-1]))
    return results[0] if len(results) == 1 else None


def acquire(world, reference, capability, floor, seed):
    start = world.spent
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback, capability.substitute}))
    passive = DeadlineController(Reference(reference, token))
    histories, probes, receipts = [], defaultdict(list), []
    checked = True
    response = None

    def test(controller):
        nonlocal checked
        trace, value, used, verified = authenticated_reset(world, reader, controller, ordinary, floor, lambda _: world.raw)
        receipts.append((value, used, verified))
        checked = verified and value >= floor
        return trace, value

    with patch.object(world, 'discovery_scope', True):
        for _ in range(SCOUTS):
            trace, _ = test(passive)
            if not checked:
                break
            histories.append(readings(trace))
        known = roles(histories) if checked else None
        if known is not None:
            for command in commands:
                scout = DeadlineController(Policy(reference, Response(*known, -1, command, 0., 0, 0)))
                for _ in range(PROBES):
                    trace, _ = test(scout)
                    if not checked:
                        break
                    probes[command].append(measured_latencies(trace, known, command))
                if not checked:
                    break
        response = choose_response(known, probes) if known is not None and checked else None
        if response is not None:
            follow = DeadlineController(Policy(reference, response))
            omission, full = [], []
            order = [False, True]*CHECKS
            Random(f'{seed}:source-check').shuffle(order)
            for include in order:
                trace, _ = test(follow if include else passive)
                if not checked:
                    break
                report = response.reply in readings(trace)
                (full if include else omission).append(report)
            if not checked or sum(full) < CHECKS-1 or any(omission):
                response = None

    charge = world.spent - start
    if any(stratum != 0 for stratum in world.discovery_strata) or charge != sum(row[1] for row in receipts):
        raise ValueError('timing evidence must retain all authenticated charges and reset strata')
    return response, charge, checked, receipts


def screen(world, reference, capability, floor, response, mode, seed):
    start = world.spent
    commands = set(capability.allowed_commands) - {reference.fallback, capability.substitute, response.command}
    options = tuple((first, second) for first in sorted(commands) for second in sorted(commands) if first != second)
    if not options or len(options) > SCREENS:
        return None, 0, True, ()

    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    actors = [DeadlineController(Policy(reference, response, pair, mode)) for pair in options]
    evidence, receipts = defaultdict(list), []
    rng = Random(f'{seed}:direction-screen')
    checked = True
    with patch.object(world, 'discovery_scope', True):
        for _ in range(SCREENS // len(options)):
            assignment = list(range(len(options)))
            rng.shuffle(assignment)
            for index in assignment:
                _, value, used, verified = authenticated_reset(world, reader, actors[index], ordinary,
                                                                floor, lambda _: world.raw)
                receipts.append((index, value, used, verified))
                checked = verified and value >= floor
                if not checked:
                    break
                evidence[index].append(value)
            if not checked:
                break
    selected = max(evidence, key=lambda index: (mean(evidence[index]), -index), default=None)
    choices = options[selected] if checked and selected is not None and mean(evidence[selected]) > floor else None
    charge = world.spent - start
    if any(stratum != 0 for stratum in world.discovery_strata) or charge != sum(row[-2] for row in receipts):
        raise ValueError('commitment screening must charge each assigned local-scope reset')
    return choices, charge, checked, tuple(receipts)

"""Discover cyclic public state and screen recurrent feedback programs."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
from itertools import product
import json
from math import gcd
from unittest.mock import patch

from wide_transfer import acquired_event_feedback as acquisition
from wide_transfer import persistent_event_feedback_development as retained
from wide_transfer import protected_acquisition_feedback as fallback_builder
from wide_transfer import recurrent_global_screen as survey
from wide_transfer import recurrent_option_learning as options
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.transport_learner import CheckedTrials


TAG = 'observable_cycle_feedback'
MIN_PERIOD, MAX_PERIOD = 3, 12
MAX_PROGRAMS = 64
BACKGROUND_CONTROL = retained.control


def cyclic_classes(training, validation):
    transitions = Counter((first, second) for path in training for first, second in zip(path, path[1:]))
    adjacency = defaultdict(set)
    for first, second in transitions:
        adjacency[first].add((second, 1))
        adjacency[second].add((first, -1))
    components = []
    while adjacency:
        root = min(adjacency)
        potential, period, waiting = {root: 0}, 0, deque([root])
        while waiting:
            vertex = waiting.popleft()
            for neighbor, increment in sorted(adjacency.pop(vertex)):
                offset = potential[vertex]+increment
                if neighbor in potential:
                    period = gcd(period, offset-potential[neighbor])
                else:
                    potential[neighbor] = offset
                    waiting.append(neighbor)
        if MIN_PERIOD <= period <= MAX_PERIOD:
            phases = {token: offset % period for token, offset in potential.items()}
            coverage = sum(count for (first, _), count in transitions.items() if first in phases)
            components.append((coverage, period, phases))
    if not components or not validation:
        return None
    _, period, phases = max(components, key=lambda component: (component[0], -component[1]))
    total = sum(len(path)-1 for path in validation)
    checked = [(phases[first]+1) % period == phases[second] for path in validation
               for first, second in zip(path, path[1:]) if first in phases and second in phases]
    aligned = sum(any(reading in phases for reading in path[:period]) for path in validation)
    if not total or len(checked) < .90*total or not all(checked) or aligned < .875*len(validation):
        return None
    return period, phases, len(checked), total, aligned


class CyclePolicy:
    guards, table = {}, {}

    def __init__(self, reference, period, phases, program, observe, evidence):
        self.representation = self
        self.reference, self.fallback = reference, reference.fallback
        self.period, self.phases, self.program = period, dict(phases), program
        self.observe, self.evidence = observe, evidence

    def public(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        reading = self.public(observation)
        phase = self.phases.get(reading) if self.observe else 0
        return self.reference.representation.start(reading), phase, False

    def advance(self, context, action, observation):
        base, phase, withdrawn = context
        reading = self.public(observation)
        found = self.phases.get(reading) if self.observe else None
        expected = (phase+1) % self.period if phase is not None else None
        invalid = self.observe and found is not None and expected is not None and found != expected
        retained_phase = found if expected is None else expected
        return self.reference.representation.advance(base, action, reading), retained_phase, withdrawn or invalid

    def action(self, context, remaining, abort=False):
        base, phase, withdrawn = context
        if abort or withdrawn:
            return self.fallback
        return self.reference.action(base, remaining) if phase is None else self.program[phase]


def control(reference, horizon, rules, *, evidence=False):
    if rules and rules[0][0][0] == TAG:
        (_, period, phases, observe), program = rules[0]
        if len(rules) != 1 or len(program) != period or not MIN_PERIOD <= period <= MAX_PERIOD:
            raise ValueError('the cyclic policy must supply one command per phase')
        return DeadlineController(CyclePolicy(reference, period, phases, tuple(program), observe, evidence))
    return BACKGROUND_CONTROL(reference, horizon, rules, evidence=evidence)


def periodic_programs(period, phases, actions, waiting, observe):
    header = TAG, period, tuple(sorted(phases.items())), observe
    half = period//2
    widths = tuple(sorted({max(1, half-1), half}))
    candidates = {}
    for a, b, shift, width in product(actions, actions, range(period), widths):
        if a == b:
            continue
        schedule = tuple(a if (phase-shift) % period < width else b if (phase-shift-half) % period < width else waiting
                         for phase in range(period))
        candidates.setdefault(schedule, f'cyclic-{a}-{b}-{shift}-{width}')
        if len(candidates) == MAX_PROGRAMS:
            break
    return [(name, ((header, program),)) for program, name in candidates.items()]


def fit(world, reference, capability, deadline, seed, floor, score, *, observe):
    if capability is None or not permits_exploration(world.interface, floor):
        raise ValueError('phase discovery requires a protected public interface')
    start = world.spent
    records, tracks, measured = [], [], {}

    def capture(trial):
        records.append(trial)
        tracks.append((trial.observation, *(step.observation for _, _, step in trial.trace if not step.done)))
        measured[id(trial)] = score(trial)
        return measured[id(trial)]

    keys, actions = options.discover(world, reference, capability, deadline, floor, capture)
    discovery = world.spent-start
    cycle = cyclic_classes(tracks[::2], tracks[1::2])
    if cycle is None or len(actions) < 2:
        def shared_discovery(_world, _reference, _contract, _deadline, _floor, observer):
            for trial in records:
                observer(trial)
            return keys, actions

        def recorded_score(trial):
            identity = id(trial)
            return measured[identity] if identity in measured else score(trial)

        with patch.object(acquisition, 'discover', shared_discovery):
            choices, status, receipt = fallback_builder.focused(world, reference, capability, deadline, seed, floor, recorded_score)
        return choices, status, dict(receipt, start=start, global_charge=receipt['global_charge']+discovery, detected_period=0)

    period, phases, checked, total, aligned = cycle
    candidates = periodic_programs(period, phases, actions, capability.substitute, observe)
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    with patch.object(survey, 'control', control), patch.object(options, 'control', control):
        choices, status, surveyed = survey.survey(world, reader, reference, capability, candidates, deadline, floor, score)
    encoded = json.dumps((period, sorted(phases.items()), [rules[0][1] for _, rules in candidates]), separators=(',', ':'))
    receipt = dict(start=start, global_charge=world.spent-start, fit_charge=0, scope_charge=0, detected_period=period,
                   labels=len(phases), validated_transitions=checked, validation_transitions=total,
                   aligned_validation_starts=aligned, surveyed=surveyed, global_options=len(candidates),
                   cyclic_fit_sha256=sha256(encoded.encode()).hexdigest())
    return choices, status, receipt

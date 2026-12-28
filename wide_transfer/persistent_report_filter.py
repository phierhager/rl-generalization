"""Learn an outcome-calibrated filter for repeated protected readouts."""

from collections import Counter
from dataclasses import dataclass
from itertools import permutations, product
from math import log
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.intervention_timing_memory import readings, token
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


SCOUTS, SOURCES, CHECKS, MAP_RESETS = 12, 6, 6, 6
LATEST, FILTER = 'latest_verified_report', 'filtered_verified_reports'
MIN_CORRELATION, MIN_LOG_LIFT = .20, .05
PERSISTENCE = (.50, .65, .80, .90, .95, .975, .999)
CORRECTNESS = (.60, .67, .73, .79, .84, .88, .91, .94, .97)
FIT_TOLERANCE = .005


@dataclass(frozen=True)
class Source:
    period: int
    commit: int
    positions: tuple
    passive: tuple
    vocabulary: tuple
    conditioning: tuple
    producer: int
    persistence: float
    correctness: float
    validation_lift: float


def cycle(histories):
    if not histories or any(trace != histories[0] for trace in histories):
        return (), None
    path = histories[0]
    for period in range(5, min(37, len(path) // 3 + 1)):
        if len(path) % period or path != path[:period]*(len(path)//period):
            continue
        template = path[:period]
        singletons = [phase for phase, word in enumerate(template) if template.count(word) == 1 and phase > 2]
        if singletons:
            return template, singletons[-1]
    return (), None


def windows(histories, template, commit):
    length, passive = len(template), frozenset(template)
    if any(len(path) % length for path in histories):
        return ()
    return tuple(tuple((phase, path[start + phase]) for phase in range(1, commit)
                       if path[start + phase] not in passive)
                 for path in histories for start in range(0, len(path), length))


def packets(histories, template, commit):
    reports = windows(histories, template, commit)
    if not reports:
        return (), (), (), ()
    count = len(reports[0])
    if count < 3 or any(len(row) != count for row in reports):
        return (), (), (), ()
    positions = tuple(tuple(sorted({record[index][0] for record in reports})) for index in range(count))
    symbols = tuple({record[index][1] for record in reports} for index in range(count))
    conditioning, support = (), symbols[0]
    if symbols[0].isdisjoint(symbols[1]) and count >= 4:
        conditioning, support = tuple(sorted(symbols[0])), symbols[1]
    first_report = int(bool(conditioning))
    if (not 2 <= len(support) <= 4 or len(conditioning) > 3
            or any(column != support for column in symbols[first_report:])):
        return (), (), (), ()
    sequences = tuple(tuple(word for _, word in row[first_report:]) for row in reports)
    return positions, tuple(sorted(support)), conditioning, sequences


def correlation(rows, size, lag):
    agreements = [first == second for row in rows for first, second in zip(row[:-lag], row[lag:], strict=True)]
    return (size*mean(agreements) - 1) / (size - 1)


def condition(belief, report, persistence, correctness):
    base = (1 - persistence) / len(belief)
    wrong = (1 - correctness) / (len(belief) - 1)
    weighted = tuple((base + persistence*probability) * (correctness if index == report else wrong)
                     for index, probability in enumerate(belief))
    likelihood = sum(weighted)
    return tuple(probability / likelihood for probability in weighted), likelihood


def estimate(records, held_out, vocabulary):
    size = len(vocabulary)
    short, long = (correlation(records, size, lag) for lag in (1, 2))
    if short < MIN_CORRELATION or long <= 0.:
        return None
    labels = {reading: index for index, reading in enumerate(vocabulary)}

    def counts(rows):
        return Counter(tuple(labels[word] for word in row) for row in rows)

    def score(traces, persistence, correctness):
        total, steps = 0., 0
        for row, occurrences in traces.items():
            belief = (1/size,)*size
            for report in row:
                belief, likelihood = condition(belief, report, persistence, correctness)
                total += occurrences * log(size*likelihood)
            steps += occurrences * len(row)
        return total / steps

    training = counts(records)
    candidates = [(score(training, persistence, correctness), persistence, correctness)
                  for persistence, correctness in product(PERSISTENCE, CORRECTNESS)]
    best_training = max(candidate[0] for candidate in candidates)
    _, persistence, correctness = max((candidate for candidate in candidates if candidate[0] >= best_training - FIT_TOLERANCE),
                                     key=lambda candidate: (candidate[1], candidate[0]))
    lift = score(counts(held_out), persistence, correctness)
    return (persistence, correctness, lift) if lift >= MIN_LOG_LIFT else None


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, period, finish, producer, source=None, mapping=(), mode=FILTER):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.period, self.finish, self.producer = period, finish, producer
        self.source, self.mapping, self.mode = source, mapping, mode
        self.labels = {reading: index for index, reading in enumerate(source.vocabulary)} if source else {}
        self.conditioning = {reading: index for index, reading in enumerate(source.conditioning)} if source else {}

    def start(self, observation):
        return 0, (), None if self.conditioning else 0, self.reference.representation.start(token(observation))

    def advance(self, state, action, observation):
        age, reports, group, reference = state
        age += 1
        reading = token(observation)
        phase = age % self.period
        if phase == 0:
            reports, group = (), None if self.conditioning else 0
        if self.source and 0 < phase < self.finish and reading not in self.source.passive:
            if group is None and phase in self.source.positions[0] and reading in self.conditioning:
                group = self.conditioning[reading]
            elif group is not None and group >= 0:
                position = len(reports) + int(bool(self.conditioning))
                if position < len(self.source.positions) and phase in self.source.positions[position] and reading in self.labels:
                    reports = (*reports, self.labels[reading])
                else:
                    group = -1
        return age, reports, group, self.reference.representation.advance(reference, action, reading)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        age, reports, group, reference = state
        phase = age % self.period
        if phase < self.finish:
            return self.producer
        if (phase == self.finish and self.mapping and group is not None and group >= 0
                and len(reports) + int(bool(self.conditioning)) == len(self.source.positions)):
            commands = self.mapping[group]
            if self.mode == LATEST:
                return commands[reports[-1]]
            size = len(commands)
            belief = (1/size,)*size
            for report in reports:
                belief, _ = condition(belief, report, self.source.persistence, self.source.correctness)
            choice = max(range(size), key=lambda index: (belief[index], index == reports[-1]))
            return commands[choice]
        return self.reference.action(reference, remaining)


def scoped_trials(world, reference, capability, floor):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    passive = DeadlineController(Reference(reference, token))

    def test(controller):
        trajectory, value, charge, verified = authenticated_reset(world, reader, controller, ordinary, floor,
                                                                    lambda _: world.raw)
        return readings(trajectory), value, charge, verified

    return passive, test


def acquire(world, reference, capability, floor, seed):
    start = world.spent
    passive, test = scoped_trials(world, reference, capability, floor)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback, capability.substitute}))
    receipts, paths = [], []
    valid, source = True, None

    def measure(actor):
        nonlocal valid
        history, value, charge, accepted = test(actor)
        receipts.append((value, charge, accepted))
        valid = accepted and value >= floor
        return history

    with patch.object(world, 'discovery_scope', True):
        for _ in range(SCOUTS):
            paths.append(measure(passive))
            if not valid:
                break
        template, commit = cycle(paths) if valid else ((), None)
        contenders = []
        if template:
            for command in commands:
                actor = DeadlineController(Policy(reference, len(template), commit, command))
                produced = []
                for _ in range(SOURCES):
                    produced.append(measure(actor))
                    if not valid:
                        break
                if not valid:
                    break
                positions, vocabulary, conditioning, records = packets(produced, template, commit)
                if records:
                    contenders.append((command, actor, positions, vocabulary, conditioning, records))
        if valid and len(contenders) == 1:
            command, actor, positions, vocabulary, conditioning, records = contenders[0]
            held_out, omissions = [], []
            assignment = [False, True]*CHECKS
            Random(f'{seed}:verified-producer').shuffle(assignment)
            for enabled in assignment:
                history = measure(actor if enabled else passive)
                (held_out if enabled else omissions).append(history)
                if not valid:
                    break
            if valid and all(history == paths[0] for history in omissions):
                held_positions, held_vocabulary, held_conditioning, checked = packets(held_out, template, commit)
                compatible = len(held_positions) == len(positions) and all(
                    min(after) >= min(before) - 1 and max(after) <= max(before) + 1
                    for before, after in zip(positions, held_positions, strict=True)
                )
                if compatible and held_vocabulary == vocabulary and held_conditioning == conditioning:
                    parameters = estimate(records, checked, vocabulary)
                    if parameters:
                        allowed = tuple(tuple(sorted(set(left) | set(right)))
                                        for left, right in zip(positions, held_positions, strict=True))
                        source = Source(len(template), commit, allowed, tuple(sorted(set(template))), vocabulary,
                                        conditioning, command, *parameters)
    charged = world.spent - start
    if charged != sum(record[1] for record in receipts) or any(world.discovery_strata):
        raise ValueError('source discovery needs authenticated command and omission trials')
    return source, charged, valid, tuple(receipts)


def map_commands(world, reference, capability, floor, source, seed):
    start = world.spent
    _, test = scoped_trials(world, reference, capability, floor)
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback, capability.substitute}))
    size, groups = len(source.vocabulary), max(1, len(source.conditioning))
    bindings = tuple((binding, *(binding[shift:] + binding[:shift] for shift in shifts))
                     for binding in permutations(commands, size) for shifts in product(range(size), repeat=groups - 1))
    if not bindings or len(bindings) > 24:
        return (), 0, True, ()
    actors = [DeadlineController(Policy(reference, source.period, source.commit, source.producer, source, binding, LATEST))
              for binding in bindings]
    outcomes = [[] for _ in actors]
    receipts = []
    valid = True
    rng = Random(f'{seed}:command-binding')
    with patch.object(world, 'discovery_scope', True):
        for _ in range(MAP_RESETS):
            order = list(range(len(actors)))
            rng.shuffle(order)
            for index in order:
                _, value, charge, verified = test(actors[index])
                receipts.append((index, value, charge, verified))
                valid = verified and value >= floor
                if not valid:
                    break
                outcomes[index].append(value)
            if not valid:
                break
    charged = world.spent-start
    if charged != sum(receipt[2] for receipt in receipts) or any(world.discovery_strata):
        raise ValueError('every command-binding trial must be charged')
    selected = max(range(len(outcomes)), key=lambda index: (mean(outcomes[index]), -index)) if valid else None
    mapping = bindings[selected] if selected is not None and mean(outcomes[selected]) > floor else ()
    return mapping, charged, valid, tuple(receipts)

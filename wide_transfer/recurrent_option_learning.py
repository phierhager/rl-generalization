"""Learn repeated action choices using only protected public trajectories."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations, islice, product
from random import Random
from statistics import mean

from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


REFERENCE_RESETS, CONTEXT_LIMIT, DEPTH = 32, 20, 3
FIT_BLOCKS, RULE_LIMIT, SCREEN_RESETS = 8, 6, 8
GLOBAL_TARGET = .70
MIN_GAIN = .008
ANY = (-1, 0, 0)


@dataclass(frozen=True)
class Context:
    reference: object
    recent: tuple
    reading: int
    counts: tuple


def signatures(reading, recent):
    return ((0, reading, 0), *((step, reading, old) for step, old in enumerate(reversed(recent), 1)
                              if old != reading))


class Policy:
    guards, table = {}, {}

    def __init__(self, reference, horizon, rules, *, evidence):
        self.representation = self
        self.reference, self.horizon, self.rules, self.evidence = reference, horizon, tuple(rules), evidence
        self.fallback = reference.fallback

    def public(self, observation):
        return observation[0] if self.evidence else observation

    def start(self, observation):
        reading = self.public(observation)
        return Context(self.reference.representation.start(reading), (), reading, (0,) * len(self.rules))

    def match(self, context):
        available = signatures(context.reading, context.recent)
        return next((number for number, (feature, _) in enumerate(self.rules) if feature == ANY or feature in available), None)

    def action(self, context, remaining, abort=False):
        if abort:
            return self.fallback
        index = self.match(context)
        if index is None:
            return self.reference.action(context.reference, remaining)
        sequence = self.rules[index][1]
        return sequence[context.counts[index] % len(sequence)]

    def advance(self, context, action, observation):
        reading = self.public(observation)
        moved = self.reference.representation.advance(context.reference, action, reading)
        count = self.match(context)
        counts = tuple(previous + (index == count) for index, previous in enumerate(context.counts))
        return Context(moved, (*context.recent, context.reading)[-DEPTH:], reading, counts)


def control(reference, horizon, rules=(), *, evidence=False):
    return DeadlineController(Policy(reference, horizon, rules, evidence=evidence))


def checked_reset(environment, reader, policy, mode, floor, score):
    start = reader.spent
    ordinary = environment.pressure_capability().catalogue.ordinary
    environment.select_pressure_mode(mode)
    try:
        sampled = protected_trial(reader, policy, floor, reader.spent + reader.interface.horizon + 1)
        return sampled, score(sampled), reader.spent - start, environment.pressure_mode_verified(mode)
    finally:
        environment.select_pressure_mode(ordinary)


def pressures(capability):
    ordinary = capability.catalogue.ordinary
    return (*(mode for mode in capability.catalogue.names if mode != ordinary), ordinary)


def screen(world, reader, reference, catalogue, candidates, deadline, floor, score):
    """Discard whole policies that reproduce an authentic protected failure."""
    horizon = world.interface.horizon
    failures, retained = [], []
    modes = pressures(catalogue)
    for name, rules in candidates:
        if reader.spent + (horizon + 1) * len(modes) * SCREEN_RESETS > deadline:
            break
        policy = control(reference, horizon, rules, evidence=True)
        if any(follows(policy, failed) for failed in failures):
            continue
        ordinary = []
        for mode, _ in product(modes, range(SCREEN_RESETS)):
            path, raw, _, verified = checked_reset(world, reader, policy, mode, floor, score)
            if not verified:
                return (), 'mode_mismatch'
            if raw < floor:
                failures.append(path)
                break
            if mode == catalogue.catalogue.ordinary:
                ordinary.append(raw)
        else:
            gain = mean(ordinary) - floor
            if gain >= MIN_GAIN:
                retained.append((gain, name, rules))
    return tuple(sorted(retained, reverse=True)), 'complete'


def discover(world, reference, capability, deadline, floor, score):
    checked, common, seen = CheckedTrials(world), Counter(), Counter()
    horizon = world.interface.horizon
    for _ in range(REFERENCE_RESETS):
        if checked.spent + horizon + 1 > deadline:
            break
        raw = protected_trial(checked, reference, floor, checked.spent + horizon + 1)
        if score(raw) < floor:
            raise ValueError('the independently protected reference did not preserve its raw floor')
        reading, recent, keys = raw.observation, (), set()
        for remaining, action, result in raw.trace:
            if remaining > 1:
                common[action] += 1
                keys.update(signatures(reading, recent))
            recent, reading = (*recent, reading)[-DEPTH:], result.observation
        seen.update(keys)
    available = tuple(action for action in capability.allowed_commands
                      if action != world.interface.fallback and action not in common)
    if not available:
        available = tuple(action for action in capability.allowed_commands if action != world.interface.fallback)
    per_reading = defaultdict(list)
    for key in sorted(seen, key=lambda item: (-seen[item], item)):
        if seen[key] >= 4:
            per_reading[key[1]].append(key)
    keys = (item for rank in range(max(map(len, per_reading.values()), default=0))
            for group in per_reading.values() for item in group[rank:rank + 1])
    return tuple(islice(keys, CONTEXT_LIMIT)), available[:4]


def fit(world, reference, keys, sequence_bank, deadline, seed, floor, score):
    checked = CheckedTrials(world)
    horizon = world.interface.horizon
    blocks = min(FIT_BLOCKS, (deadline - checked.spent) // ((horizon + 1) * max(1, len(keys) * len(sequence_bank))))
    if not keys or not sequence_bank or blocks < 4:
        return ()
    evidence = defaultdict(list)
    stream = Random(f'option-fit-order:{seed}')
    for block in range(blocks):
        jobs = list(product(keys, sequence_bank))
        stream.shuffle(jobs)
        for key, commands in jobs:
            policy = control(reference, horizon, ((key, commands),))
            trial = protected_trial(checked, policy, floor, checked.spent + horizon + 1)
            evidence[key, commands, block % 2].append(score(trial))
    choices = []
    for key, commands in product(keys, sequence_bank):
        samples = [evidence[key, commands, fold] for fold in (0, 1)]
        gain = min(mean(group) for group in samples) - floor
        if gain >= MIN_GAIN and all(min(group) >= floor for group in samples):
            choices.append((gain, key, commands))
    ranked = []
    for _, key, commands in sorted(choices, reverse=True):
        if all(key[1] != other[1] for other, _ in ranked):
            ranked.append((key, commands))
        if len(ranked) == RULE_LIMIT:
            break
    return tuple(ranked)


def subset_review(world, reader, reference, capability, fitted, deadline, floor, score):
    """Find a pressure-tested subset without enumerating smaller successes."""
    for count in range(len(fitted), 0, -1):
        candidates = [(f'contextual-{index}', subset) for index, subset in enumerate(combinations(fitted, count))]
        accepted, status = screen(world, reader, reference, capability, candidates, deadline, floor, score)
        if accepted or status == 'mode_mismatch':
            return accepted, status
    return (), 'complete'


def propose(world, reference, capability, deadline, seed, floor, score):
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    original = checked.spent
    keys, alternatives = discover(world, reference, capability, deadline, floor, score)
    sequences = tuple((action,) for action in alternatives)
    pairs = tuple((a, b) for a, b in product(alternatives, repeat=2) if a != b)
    global_bank = [(f'global-{index}', ((ANY, sequence),)) for index, sequence in enumerate((*sequences, *pairs))]
    stage_budget = max(0, (deadline - checked.spent) // 3)
    globals_, status = screen(world, checked, reference, capability, global_bank, checked.spent + stage_budget, floor, score)
    log = dict(start=original, global_charge=checked.spent-original, feature_count=len(keys), global_positive=len(globals_))
    if status == 'mode_mismatch' or globals_ and globals_[0][0] >= GLOBAL_TARGET * (1. - floor):
        return globals_, status, dict(log, fit_charge=0, scope_charge=0, rules=0)
    start = checked.spent
    cap = world.interface.horizon + 1
    reserve = len(pressures(capability)) * SCREEN_RESETS * cap * 2
    fitted = fit(world, reference, keys, sequences, deadline-reserve, seed, floor, score)
    change = checked.spent
    context, status = subset_review(world, checked, reference, capability, fitted, deadline, floor, score)
    return tuple(sorted((*globals_, *context), reverse=True)), status, dict(
        log, fit_charge=change-start, scope_charge=checked.spent-change, rules=len(fitted))

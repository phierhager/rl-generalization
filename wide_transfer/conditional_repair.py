"""Probe protected continuations at a nominated public history before repairing."""

from collections import Counter, defaultdict
from random import Random
from statistics import mean

from wide_transfer.core import episode
from wide_transfer.observed_decision_transfer import controller as decision
from wide_transfer.repair_bank import SCREEN_ROUNDS, evaluate_rounds, retained_candidates, select as ordinary_repair


PROBE_EQUIVALENTS = 36
SCREEN_ROUNDS_EXTRA = 6
RESERVE = PROBE_EQUIVALENTS + 2 * SCREEN_ROUNDS_EXTRA
MIN_CONTEXT_TRIALS = 2
CONTEXT_GAIN = .02
SCREEN_MARGIN = -.015


def observation_at(trial, age):
    if len(trial.trace) <= age:
        return None
    return trial.observation if age == 0 else trial.trace[age - 1][2].observation


def incumbents(plan):
    return {age: (default, dict(rules)) for age, default, rules in plan}


def targets(evidence, bank, observed, seed, primary):
    """Nominate one observed minority context per intervention time."""
    policies = (None, *bank)
    rng = Random(f'repair-bank:{seed}')
    samples = iter(observed)
    counts, scores, overall = defaultdict(Counter), defaultdict(list), defaultdict(list)
    commands = defaultdict(list)
    for age, command in sorted(key for key in evidence if key is not None and evidence[key]):
        commands[age].append(command)
    for _ in range(SCREEN_ROUNDS):
        ordered = list(policies)
        rng.shuffle(ordered)
        for proposal in ordered:
            trial, value = next(samples)
            if proposal is None:
                for age in commands:
                    counts[age][observation_at(trial, age)] += 1
            elif len(proposal) == 1 and proposal[0][1] is not None and not proposal[0][2]:
                age, command, _ = proposal[0]
                reading = observation_at(trial, age)
                counts[age][reading] += 1
                scores[age, reading, command].append(value)
                overall[age, command].append(value)

    selected = incumbents(primary)
    result = []
    for age, available in commands.items():
        readings = counts[age]
        readings.pop(None, None)
        if len(readings) < 2:
            continue
        reading = min(readings, key=lambda candidate: (readings[candidate], candidate))
        default, rules = selected.get(age, (None, {}))
        current = rules.get(reading, default)
        alternatives = [action for action in available if action != current]
        if not alternatives:
            continue

        def priority(action):
            recent = scores[age, reading, action]
            prior = [entry.value for entry in evidence[age, action]
                     if age < len(entry.observations) and entry.observations[age] == reading]
            summary = overall[age, action]
            values = recent or prior or summary
            tier = 2 if recent else 1 if prior else 0
            return tier, mean(values) if values else 0., -action

        result.append((age, reading, current, max(alternatives, key=priority)))
    return tuple(result)


def probe(world, reference, target, exchanges, floor, score):
    """Complete a continuation only on the preselected common-prefix event."""
    age, reading, original, challenger = target
    cap = world.interface.horizon + 1
    start = world.spent
    deadline = start + exchanges * cap
    policies = tuple(decision(reference, (age, reference.fallback, ((reading, action),))) for action in (original, challenger))
    returned = ([], [])
    attempts, stopped = 0, 0
    while world.spent + cap <= deadline:
        branch = int(len(returned[1]) < len(returned[0]))
        trial = episode(world, deadline, policies[branch])
        value = score(trial)
        if not 0. <= value <= 1.:
            raise ValueError('the conditional probe went outside the raw outcome envelope')
        attempts += 1
        if observation_at(trial, age) == reading:
            returned[branch].append(value)
        else:
            stopped += 1
    averages = tuple(mean(values) if values else None for values in returned)
    supported = (all(len(values) >= MIN_CONTEXT_TRIALS for values in returned) and min(returned[1]) >= floor
                 and averages[1] - averages[0] > CONTEXT_GAIN)
    return dict(age=age, observation=reading, incumbent=original, challenger=challenger, attempts=attempts,
                stopped=stopped, interactions=world.spent - start, samples=tuple(map(len, returned)),
                means=averages, challenger_min=min(returned[1]) if returned[1] else None, supported=supported)


def edit(primary, supports):
    updated = incumbents(primary)
    for tested in supports:
        if tested['supported']:
            default, rules = updated.setdefault(tested['age'], (None, {}))
            rules[tested['observation']] = tested['challenger']
    return tuple((age, default, tuple(sorted(rules.items()))) for age, (default, rules) in sorted(updated.items()))


def select(world, reference, evidence, previous, single, seed, floor, score, conditional):
    """Use the same protected records in both arms and keep the final audit fresh."""
    observed = []

    def capture(trial):
        value = score(trial)
        observed.append((trial, value))
        return value

    original, selection = ordinary_repair(world, reference, evidence, previous, single, seed, floor, capture)
    start = world.spent
    nominated = targets(evidence, retained_candidates(evidence, previous, single), observed, seed, original) if original and observed else ()
    probes = [probe(world, reference, target, PROBE_EQUIVALENTS // len(nominated), floor, score) for target in nominated]
    challenger = edit(original, probes) if original is not None else None
    screened = None
    if challenger != original:
        evidence = evaluate_rounds(world, reference, (original, challenger), Random(f'conditional-repair:{seed}'),
                                   floor, score, SCREEN_ROUNDS_EXTRA)
        incumbent, candidate = evidence[original], evidence[challenger]
        screened = dict(incumbent=mean(incumbent), challenger=mean(candidate), challenger_min=min(candidate),
                        accepted=min(candidate) >= floor and mean(candidate) - mean(incumbent) >= SCREEN_MARGIN)
    promoted = conditional and screened is not None and screened['accepted']
    metadata = dict(original=original, contrasted=challenger, probes=probes, screen=screened,
                    interactions=world.spent - start, promoted=promoted)
    return challenger if promoted else original, selection, metadata

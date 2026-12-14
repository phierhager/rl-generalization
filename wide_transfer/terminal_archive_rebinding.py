"""Refit terminal action maps using compositions of archived checked transitions."""

from hashlib import sha256
from itertools import product
from random import Random
from unittest.mock import patch

from wide_transfer import calendar_relabeling_study as study


RESET_COUNT = 8
MAX_MAPS = 3


def binding(rules):
    header, _ = rules[0]
    tag = header[0]
    if tag == study.calendar.TAG:
        model, goal, _ = header[2]
        return study.calendar.FULL, model, goal
    if tag == study.calendar.earlier.TAG:
        model, goal = header[2]
        return study.calendar.LEGACY, model, goal
    return None


def compositions(checked, states):
    identity = tuple(range(states))
    permutations = {effect for _, _, effect in checked if sorted(effect) == list(identity)}
    if len(permutations) > MAX_MAPS:
        return ()
    available = {identity}
    for effect in permutations:
        available.update((effect, tuple(effect.index(target) for target in identity)))
    generators = tuple(sorted(available))
    result = set(generators)
    for depth in (2, 3):
        for chain in product(generators, repeat=depth):
            composed = identity
            for step in chain:
                composed = tuple(step[state] for state in composed)
            result.add(composed)
    return result


def observe_directions(histories, width, states, idle, planned, delivery):
    recorded = {}
    for path in histories:
        for _, word, action, following in path:
            if not all(type(token) is int and 0 <= token < width*states for token in (word,following)):
                return None, 'incompatible_readout'
            prior, cue = divmod(word, width)
            successor = following//width
            assigned = planned.get(cue, delivery.get(cue, idle))
            if action != assigned and prior != successor:
                return None, 'changed_direction_assignment'
            if action == assigned:
                if cue in delivery and prior == successor:
                    return None, 'changed_delivery_assignment'
                if cue in planned:
                    recorded.setdefault(cue, set()).add((prior, successor))
    return recorded, 'checked'


def refit(histories, kind, model):
    if kind == study.calendar.LEGACY:
        width, early, controls, states, idle = model
    else:
        width, states, idle, controls, calendar = model
        early = ()
    planned = {cue: command for cue, command, _ in controls}
    train, status = observe_directions(histories[::2], width, states, idle, planned, dict(early))
    if train is None:
        return (), dict(status=status)
    candidates = compositions(controls, states)
    if not candidates:
        return (), dict(status='library_limit')
    fitted = []
    for cue, command in planned.items():
        pairs = train.get(cue, ())
        if len(pairs) < 2:
            return (), dict(status='insufficient_direction_observations')
        compatible = [table for table in candidates if all(table[before] == after for before, after in pairs)]
        if len(compatible) != 1:
            return (), dict(status='unresolved_successor', compatible=len(compatible), library=len(candidates))
        fitted.append((cue, command, compatible[0]))
    held, status = observe_directions(histories[1::2], width, states, idle, planned, dict(early))
    if held is None:
        return (), dict(status=status)
    for cue, _, table in fitted:
        pairs = held.get(cue, ())
        if len(pairs) < 2 or any(table[before] != after for before, after in pairs):
            return (), dict(status='held_direction_mismatch')
    if kind == study.calendar.LEGACY:
        changed = width, early, tuple(fitted), states, idle
    else:
        changed = width, states, idle, tuple(fitted), calendar
    changed_directions = sum(known[2] != current[2] for known, current in zip(controls, fitted, strict=True))
    return changed, dict(status='validated', library=len(candidates), changed_directions=changed_directions)


def target_order(size, previous, seed, maximum):
    order = Random(f'{seed}:archive-goal').sample(range(size), size)
    order.remove(previous)
    return (previous, *order)[:maximum]


def reopen(world, reference, capability, deadline, seed, floor, score, previous):
    start, cap = world.spent, world.interface.horizon+1
    proof = dict(start=start, fit_charge=0, model='archive_unavailable', revalidation='unused',
                 reused=False, goal=None, checks=(), source=(), searches=())
    saved = binding(previous) if previous else None
    if saved is None or start+(RESET_COUNT+1)*cap > deadline:
        return (), 'complete', proof
    kind, original, goal = saved
    commands = tuple(sorted(set(capability.allowed_commands)-{reference.fallback}))
    reader = study.base.CheckedTrials(study.base.EvidenceEpisodes(world, world.read_before_action))
    exploration = study.base.DeadlineController(study.base.exploration.Nonrepeating(commands, reference.fallback,
                                                                                   f'{seed}:archive-source'))
    ordinary = capability.catalogue.ordinary
    histories, source, searches = [], [], []
    rules, verified = (), True
    with patch.object(world, 'discovery_scope', True):
        for _ in range(RESET_COUNT):
            trial, raw, cost, verified = study.base.authenticated_reset(world, reader, exploration, ordinary, floor, score)
            source.append((None, raw, cost, verified))
            if not verified or raw < floor:
                verified = False
                break
            words = trial.observation[0], *(outcome.observation[0] for _, _, outcome in trial.trace)
            histories.append(tuple((age, words[age], action, words[age+1])
                                   for age, (_, action, _) in enumerate(trial.trace)))
        model, evidence = refit(histories, kind, original) if verified else ((), dict(status='invalid_receipt'))
        if model:
            size, index = study.endpoint(kind, model)
            for target in target_order(size, goal, seed, study.calendar.earlier.method.SEARCH_LIMIT):
                if world.spent+cap > deadline:
                    break
                actor = study.restore(reference, world.interface.horizon, study.goal_program(kind, model, target), evidence=True)
                trial, raw, cost, verified = study.base.authenticated_reset(world, reader, actor, ordinary, floor, score)
                reached = index(trial.trace[-1][2].observation[0]) if len(trial.trace) >= cap-2 else None
                searches.append((target, raw, cost, verified, reached))
                if not verified or raw < floor:
                    verified = False
                    break
                if raw > floor and reached is not None:
                    rules = study.goal_program(kind, model, reached)
                    break
    spent = world.spent-start
    if spent != sum(row[2] for row in (*source,*searches)) or world.spent > deadline:
        raise ValueError('archived directions need a charged current-law verification')
    counts = sum(target == reached for target, _, _, _, reached in searches)
    proof.update(model='rechecked_archive', revalidation=evidence['status'], tested=counts, reused=bool(rules),
                 source=tuple(source), searches=tuple(searches), source_hash=sha256(repr(histories).encode()).hexdigest(),
                 fit_charge=spent, evidence=evidence, goal=searches[-1][-1] if rules else None)
    proposals = ((0., rules[0][0][0], rules),) if rules else ()
    return proposals, 'complete' if verified else 'mode_mismatch', proof

"""Locate a replay boundary using held-out single-command interventions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import preview_replay_development as replay
from wide_transfer import spaced_reply_probe_development as probes


design, trajectory, protected = replay.design, replay.trajectories, replay.protected
PASSIVE, RANDOM, MAX_LAG, REPEATS = 12, 36, 4, 2


def nominate_marker(reference, mixed):
    seen = set(reference.ravel())
    for age in range(1, mixed.shape[1] - MAX_LAG):
        halves = [Counter(words[:, age]) for words in (mixed[::2], mixed[1::2])]
        common = {int(value) for value in halves[0].keys() & halves[1].keys() - seen
                  if all(counts[value] >= 3 for counts in halves)}
        if common:
            return age, min(common)
    return None


def discover(trials, reference, cap, seed):
    commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
    baseline = trajectory.gather(trials, reference, PASSIVE, 'preview_reference')
    explorer = trajectory.TimedProbe(reference, commands, f'{seed}:preview-mixed')
    mixed = trajectory.gather(trials, explorer, RANDOM, 'preview_unstructured')
    target = nominate_marker(baseline[0], mixed[0]) if baseline is not None and mixed is not None else None
    if target is None:
        return None, dict(stage='marker_unresolved')
    mark_age, marker = target
    controls = set(baseline[1].ravel())
    active = tuple(command for command in commands if command not in controls)
    actor = probes.AssignedProbe(reference, trials.span)
    phase = min(mark_age-1, trials.span-2)
    search = range(max(1, phase-MAX_LAG+1), phase+1)
    if trials.available() < len(search) * len(active) * REPEATS:
        return None, dict(stage='probe_budget', mark_age=mark_age)
    hits = []
    for age, command in product(search, active):
        actor.schedule = ({age: command},)
        observed = trajectory.gather(trials, actor, REPEATS, 'preview_forced_command')
        if observed is None:
            return None, dict(stage='unverified_boundary_assignment', mark_age=mark_age)
        words, actions = observed
        if not (actions[:, age] == command).all():
            return None, dict(stage='unverified_boundary_assignment', mark_age=mark_age)
        direct = (words[:, age+1] == marker).all()
        quiet = (words[:, :age+1] != marker).all()
        if direct and quiet:
            hits.append((age, command))
    if hits:
        boundary, command = min(hits)
        if boundary > search.start:
            actor.schedule = ({boundary: command},)
            confirmed = trajectory.gather(trials, actor, 6, 'preview_boundary_check')
            if confirmed is not None and (confirmed[0][:, boundary+1] == marker).all():
                return boundary, dict(stage='checked_boundary', mark_age=mark_age, command=command)
    return None, dict(stage='boundary_unresolved', mark_age=mark_age)


def evaluate(family, law, seed, boundary, search_cost):
    world = design.Episodes(family, law, 0, f'{seed}:fit')
    try:
        cap, reference = world.pressure_capability(), design.reference(world)
        trials = trajectory.evidence.Trials(world, cap, protected.FIT_BUDGET-search_cost, world.baseline, lambda _: world.raw)
        commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        samples = []
        if boundary is not None:
            policy = trajectory.DeadlineController(replay.Preview(reference, boundary, commands=commands, seed=seed))
            with patch.object(world, 'discovery_scope', True):
                samples = trials.gather(policy, trials.available(), 'learned_boundary_trajectories')
        fit_cost, floor = world.spent, world.baseline
        if sum(receipt[2] for receipt in trials.receipts) != fit_cost:
            raise ValueError('the return fit must charge every interaction')
        bank, _ = replay.enroll(samples, boundary, floor, canonical=True)
        rules = (((replay.TAG, True, (boundary, bank)), ()),) if bank and trials.clean else ()
    finally:
        world.close()
    status, charge = None, 0
    if rules:
        with patch.object(protected, 'design', design):
            status, charge, _ = protected.sentinel(family, law, seed, search_cost+fit_cost)
    with patch.object(protected.audit, 'restore', replay.restore):
        scores = protected.audit.admit_and_assess(design, family, law, seed, rules if status is None else (),
                                                   search_cost+fit_cost+charge)
    audit = scores.pop('audit')
    scores.pop('mode')
    return dict(admission=audit['status'], fit_cost=fit_cost, episodes=len(samples), **scores)


def case(identity):
    family, law, draw = identity
    seed = f'disclosed-checked-preview-boundary:{family}:{draw}'
    world = design.Episodes(family, law, 0, f'{seed}:boundary')
    try:
        cap, ref = world.pressure_capability(), design.reference(world)
        trials = trajectory.evidence.Trials(world, cap, protected.FIT_BUDGET, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            learned, details = discover(trials, ref, cap, seed)
        spent = world.spent
        if sum(receipt[2] for receipt in trials.receipts) != spent:
            raise ValueError('the boundary audit must charge every interaction')
    finally:
        world.close()
    return [dict(family=family, law=law, draw=draw, arm=arm, boundary=boundary, search_cost=spent, **details,
                 **evaluate(family, law, seed, boundary, spent))
            for arm, boundary in (('learned', learned), ('supplied', design.TASKS[family].FIRST))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', required=True, type=int)
    parser.add_argument('--draws', default=8, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cases = product(replay.FAMILIES, ('stationary', 'objective', 'observation', 'actions'),
                    range(args.first_draw,args.first_draw+args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(case, cases) for row in batch])

"""Use per-command intervention evidence to locate a productive public event."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_boundary_development as event
from wide_transfer.envelope_panel import Family
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE


def nominate(words, commands, idle, eligible):
    records = defaultdict(lambda: (defaultdict(list), defaultdict(list)))
    for index, (readings, actions) in enumerate(zip(words, commands, strict=True)):
        for key, age in event.events(readings):
            if (eligible is None or key in eligible) and age < len(actions) and age+1 < len(readings):
                records[key][index % 2][int(actions[age])].append((age, readings[age+1] != readings[age]))
    choices = []
    for key, (first, second) in records.items():
        known = first.keys() & second.keys()
        controls = first[idle], second[idle]
        if any(len(group) < 4 or mean(int(changed) for _, changed in group) > .25 for group in controls):
            continue
        for command in sorted(known - {idle}):
            trials = first[command], second[command]
            if any(len(group) < 2 for group in trials):
                continue
            conditional = [mean(int(changed) for _, changed in group) for group in trials]
            if min(conditional) >= .75:
                ages = [age for group in trials + controls for age, _ in group]
                choices.append((len(ages), min(conditional), -mean(ages), key, command))
    return max(choices)[-2:] if choices else (None, None)


def search(trials, reference, cap, seed, ranked, reference_context):
    trajectory, earlier = event.trajectory, event.earlier
    passive = trajectory.gather(trials, reference, earlier.PASSIVE, 'preview_reference')
    if passive is None:
        return None, None
    controls = set(map(int, passive[1].ravel()))
    if len(controls) != 1:
        return None, None
    idle, = controls
    commands = tuple(action for action in cap.allowed_commands if action != reference.fallback)
    exploration = event.BalancedSurvey(reference, commands, idle, f'{seed}:balanced-interventions')
    logged = trajectory.gather(trials, exploration, earlier.RANDOM, 'preview_unstructured')
    if logged is None:
        return None, None
    eligible = None
    if ranked and reference_context:
        occurrences = Counter(key for words in passive[0] for key, _ in event.events(words))
        eligible = {key for key, count in occurrences.items() if count >= earlier.PASSIVE - 2}
    key, action = (nominate(*logged, idle, eligible) if ranked else
                   (event.discover_key(*logged, idle), min(set(commands) - {idle})))
    if key is None:
        return None, None
    effects = event.pulse_check(trials, reference, key, action, True)
    quiet = event.pulse_check(trials, reference, key, idle, False)
    return (key if effects and quiet else None), action


def panel(family, inert):
    base = event.JITTERED[family]

    class Masked(base):
        def update(self, command, regime, active):
            super().update(KEEP if command == inert else command, regime, active)

    previous = event.design
    families = {family: Family(base.horizon, base.baseline, True)}

    def episodes(law, seed):
        with patch.multiple(previous, TASKS={family: Masked}, FAMILIES=families):
            return previous.Episodes(family, law, 0, seed)

    return episodes


def compare(identity, *, reference_context):
    family, inert, law, draw = identity
    episodes, trajectory = panel(family, inert), event.trajectory
    seed = f'disclosed-command-specific-events:{family}:{draw}'
    rows = []
    for arm, ranked in (('first_active', False), ('checked_action', True)):
        world = episodes(law, f'{seed}:fit')
        try:
            cap, reference = world.pressure_capability(), event.design.reference(world)
            trials = trajectory.evidence.Trials(world, cap, 18_000, world.baseline, lambda _: world.raw)
            with patch.object(world, 'discovery_scope', True):
                key, action = search(trials, reference, cap, seed, ranked, reference_context)
            cost = world.spent
            if cost != sum(item[2] for item in trials.receipts):
                raise ValueError('charge all held pulse and nomination evidence')
        finally:
            world.close()
        world = episodes(law, f'{seed}:verify')
        try:
            cap, reference = world.pressure_capability(), event.design.reference(world)
            trials = trajectory.evidence.Trials(world, cap, 18_000, world.baseline, lambda _: world.raw)
            exact = 0
            for _ in range(24):
                sample = trials.sample(reference, 'held_opening')
                if sample is None:
                    raise ValueError('each held reference needs a verified reset')
                trial, _ = sample
                words, _ = trajectory.path(trial)
                location = next((age for observed, age in event.events(words) if observed == key), None)
                exact += location == world.task.FIRST
            rows.append(dict(family=family, inert=inert, law=law, draw=draw, arm=arm, action=action,
                             nominated=key is not None, exact=exact, opportunities=24, charge=cost))
        finally:
            world.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference-context', action='store_true')
    args = parser.parse_args()
    cases = product(event.JITTERED, (FAST, REVERSE, None), ('stationary', 'observation'),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        run = partial(compare, reference_context=args.reference_context)
        write_csv(args.output, [item for group in pool.map(run, cases) for item in group])

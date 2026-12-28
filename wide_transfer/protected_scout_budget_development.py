"""Compare a public-effect selector with protected discovery that keeps both scouts available."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import protected_command_effect_scout_development as checked
from wide_transfer import protected_reply_relevance_development as challenge
from wide_transfer.panel import REGIMES


DRAWS = range(2310880, 2310892)
ARMS = 'public_effect_choice', 'balanced_scouts', 'payoff_directed_scouts'
scouts = checked.previous
METHODS = scouts.scouts.Repeated, scouts.ReachableUntried


def choose(arm, initial, count, positives):
    if arm == ARMS[0]:
        return initial
    if arm == ARMS[1] or abs(positives[0]-positives[1]) < 2:
        return count % 2
    stronger = int(positives[1] > positives[0])
    return 1-stronger if count % 4 == 0 else stronger


def run_scouts(family, law, seed, commands, floor, arm, initial):
    count = checked.CLOCKS[-1] - checked.PILOT

    def collect(trials, capability):
        fallback = trials.world.interface.fallback
        allowed = tuple(sorted(set(capability.allowed_commands) - {fallback}))
        if allowed != commands:
            raise ValueError('the randomized pilot and both scouts require the same protected commands')
        actors = [scouts.live.DeadlineController(method(commands, fallback, f'{seed}:strategy:{index}'))
                  for index, method in enumerate(METHODS)]
        positives, choices, history = [0, 0], [], []
        for index in range(count):
            selected = choose(arm, initial, index, positives)
            result = trials.gather(actors[selected], 1, 'protected_scout_allocation')
            if len(result) != 1:
                raise ValueError('the allocation needs a verified protected reset at each comparison')
            row, = scouts.live.histories(result)
            positives[selected] += int(row[2] > floor)
            choices.append(selected)
            history.append(row)
        return choices, history

    return scouts.evidence.protected(scouts.panel, family, law, f'{seed}:comparison', count, collect)


def evaluate(family, law, draw, variant):
    seed = f'disclosed-protected-scout-budget:{family}:{law}:{draw}'
    commands, pilot, pilot_charge = checked.probe(family, law, f'{seed}:pilot', f'{seed}:uniform',
                                                  checked.PILOT, scouts.uniform)
    difference, tail = checked.reply_test(pilot, commands, int.from_bytes(seed.encode(), 'big'))
    selected = int(tail <= checked.ALPHA and difference >= checked.MIN_DIFFERENCE)
    floor = scouts.panel.FAMILIES[family].baseline
    initial = [row[2] > floor for row in pilot]
    rows = []
    prior_charge = None
    for arm in ARMS:
        (choices, history), charge = run_scouts(family, law, seed, commands, floor, arm, selected)
        paid = [len(actions)+1 for _, actions, _ in history]
        if sum(paid) != charge or (prior_charge is not None and paid != prior_charge):
            raise ValueError('the protected scout budgets must charge the same complete interactions')
        prior_charge = paid
        positive = [row[2] > floor for row in history]
        for clock in checked.CLOCKS:
            depth = clock - checked.PILOT
            scout_choices = choices[:depth]
            discovered = positive[:depth]
            first = next((index for index, hit in enumerate(discovered, checked.PILOT+1) if hit), None)
            rows.append(dict(family=family, law=law, draw=draw, variant=variant, arm=arm, resets=clock,
                             charge=pilot_charge+sum(paid[:depth]), gate=selected,
                             positive_pilot=sum(initial), after_pilot=sum(discovered), first_after_pilot=first,
                             discovered=any(initial) or any(discovered), reachable_resets=sum(scout_choices),
                             repeated_resets=len(scout_choices)-sum(scout_choices)))
    return rows


def compare(case):
    family, law, draw, variant = case
    if variant == 'late_display':
        with patch.dict(challenge.tasks.TASKS, {challenge.MOTIF: challenge.LateDisplay}):
            return evaluate(family, law, draw, variant)
    return evaluate(family, law, draw, variant)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = DRAWS[:1] if args.smoke else DRAWS
    base = product(scouts.panel.NOMINATIONS, sorted(REGIMES), draws, ('ordinary',))
    stress = product((challenge.MOTIF,), (challenge.LAW,), draws, ('late_display',))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, (*base, *stress)) for row in group])

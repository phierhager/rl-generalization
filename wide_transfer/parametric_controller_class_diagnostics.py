"""Enumerate decision classes on the disclosed parametric-mode mechanism."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer.panel import REGIMES
from wide_transfer.protected_excitation_external_tasks import COMMANDS, ParametricModes
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE


def assessed(profile, law, act):
    world = ParametricModes(f'disclosed-parametric-class:{profile}:{law}', law)
    with patch.object(world.rng, 'randrange', return_value=profile):
        world.reset(law, True, (0., 0.), (False, False))
    for age in range(world.horizon - 1):
        chosen = act(age, world.settings[-1], world.state)
        if law == 'actions' and chosen in (SECURE, REVERSE):
            chosen = SECURE if chosen == REVERSE else REVERSE
        _, payout, done = world.step(chosen, law, True)
        if done:
            return (payout - world.baseline) / (world.ceiling - world.baseline)
    raise ValueError('finish the reference episode through the actual process')


def compare(case):
    profile, law = case
    task = ParametricModes
    target = (profile % 2) ^ (law == 'objective')

    def optimum(age, setting, state):
        costs = task.costs(state, setting, age, target, law == 'dynamics')
        return COMMANDS[min(range(len(COMMANDS)), key=costs.__getitem__)]

    stationary = max(assessed(profile, law, lambda age, setting, state: table[setting])
                     for table in product(COMMANDS, repeat=len(task.depths)))
    periodic = max(assessed(profile, law, lambda age, setting, state: commands[age % length])
                   for length in range(2, 6) for commands in product(COMMANDS, repeat=length))
    return dict(profile=profile, law=law, relay_policy_ceiling=stationary, periodic_policy_ceiling=periodic,
                state_informed=assessed(profile, law, optimum))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(compare, product(range(len(ParametricModes.profiles)), REGIMES)))
    write_csv(args.output, rows)

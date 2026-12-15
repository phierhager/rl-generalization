"""Screen coherent command reassignments of archived complete programs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import program_archive_locality_development as programs
from wide_transfer.envelope_learner import DeadlineController


FIRST, SECOND, CHECK = 2, 2, 4
FITTING = 6 * FIRST + 2 * SECOND + CHECK
ARMS = 'uniform_complete_fit', 'checked_command_reassignment'


def variants(bank, commands):
    for order in permutations(commands):
        translation = dict(zip(commands, order, strict=True))
        yield order, {root: tuple(translation[action] for action in tape) for root, tape in bank.items()}


def search(design, family, law, seed, stationary_gain, previous):
    bank, old_maximum, commands, _ = previous
    world = design.Episodes(family, law, 0, seed)
    try:
        with patch.object(world, 'discovery_scope', True):
            ref = design.reference(world)
            trials = programs.slot.trials(world, programs.events.PASSIVE + FITTING)
            maximum, current = programs.setup(trials, world, ref)
            if not bank or not 0 < maximum <= old_maximum or commands != current:
                return {}, maximum, (), world.spent, False, not trials.clean
            candidates = dict(variants(bank, commands))
            payouts = {order: [] for order in candidates}
            rng = Random(f'{seed}:command-reassignment-order')
            width = design.ceiling(family, law) - world.baseline

            def probe(orders, count, label):
                groups = [order for order in orders for _ in range(count)]
                rng.shuffle(groups)
                for order in groups:
                    policy = DeadlineController(programs.events.VariableEvents(ref, maximum, None, candidates[order]))
                    outcome = trials.sample(policy, label)
                    if outcome is None:
                        return False
                    payouts[order].append((outcome[1] - world.baseline) / width)
                return True

            def ranking(order):
                return -mean(payouts[order]), order

            complete = probe(candidates, FIRST, 'command_reassignment_screen')
            finalists = sorted(candidates, key=ranking)[:2] if complete else ()
            if not finalists or not probe(finalists, SECOND, 'command_reassignment_refine'):
                return {}, maximum, (), world.spent, False, not trials.clean
            winner = min(finalists, key=ranking)
            previous_trials = len(payouts[winner])
            confirmed = probe((winner,), CHECK, 'independent_command_reassignment_return')
            minimum = max(.10, .80 * stationary_gain)
            proposed = confirmed and mean(payouts[winner][previous_trials:]) >= minimum
            return candidates[winner] if proposed else {}, maximum, winner, world.spent, proposed, not trials.clean
    finally:
        world.close()


def compare(identity):
    family, draw = identity
    design = programs.PANELS[family]
    seed = f'disclosed-command-transport-of-programs:{family}:{draw}'
    previous = programs.stationary(design, family, f'{seed}:prior')
    retained, _ = programs.assess(design, family, 'stationary', f'{seed}:prior-confirmation', *previous[:2])
    rows = []
    for law in programs.LAWS:
        old_gain, _ = programs.assess(design, family, law, f'{seed}:independent-score', *previous[:2])
        fresh, count, _, charge, scope = programs.train(design, family, law, f'{seed}:new-law', previous, programs.UNIFORM)
        candidate, maximum, order, spent, approved, candidate_scope = search(
            design, family, law, f'{seed}:new-law', retained, previous)
        for arm, bank, horizon, used, proposal, bad in (
            (ARMS[0], fresh, count, charge, bool(fresh), scope),
            (ARMS[1], candidate, maximum, spent, approved, candidate_scope),
        ):
            gain, assessment_scope = programs.assess(design, family, law, f'{seed}:independent-score', bank, horizon)
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, prior_gain=old_gain, gain=gain,
                             nominated=proposal, nonidentity=bool(arm == ARMS[1] and order and order != previous[2]),
                             fitting_charge=used, scope_failure=bad or assessment_scope))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(programs.FAMILIES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])

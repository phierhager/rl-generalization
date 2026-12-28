"""Use early return-map evidence to reserve work for the better-supported proposal path."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_program_return_screen as program
from wide_transfer import ordered_program_discovery_development as order


budget, maps = program.inherited.budget, program.live.maps
ROSTER, PANELS = order.ROSTER, order.prior.PANELS
NAMESPACE = 'disclosed-prefix-evidence-program-priority'
ARMS = 'prior_service', 'program_first', 'prefix_priority'
PROTECTED_SCHEDULE = 'protect_short_schedule'


def choose(trials, reference, capability, seed, *, placebo, counts, arm, counters, screening, program_counts,
           priority, protect_schedule):
    boundary = program.live.service.learner.prior.boundary
    reserve = boundary.PASSIVE + boundary.RANDOM + 12
    planned = len(maps.WIDTHS)*maps.REPEATS
    if placebo or trials.available() < planned + maps.CHECK + reserve:
        return program.BASE_MAP(trials, reference, capability, seed, placebo=placebo, counts=counts,
                                arm=arm, counters=counters)

    commands = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    rng = Random(f'{seed}:live-occupancy-assignment')
    widths = list(maps.WIDTHS)*maps.REPEATS
    rng.shuffle(widths)

    def gather(block):
        histories = []
        for width in block:
            plan = tuple(rng.choice(commands) for _ in range(width))
            outcome = trials.sample(maps.actor(plan, reference), 'randomized_context_map')
            if outcome is None:
                break
            histories.append(outcome)
        return histories

    start, received = trials.world.spent, len(trials.receipts)
    prefix = gather(widths[:budget.PREFIX])
    counts['map_charge'] += trials.world.spent-start
    counts['map_trials'] += len(trials.receipts)-received
    if not trials.clean or len(prefix) != budget.PREFIX:
        return ()
    gains = sum(value-trials.floor >= budget.WIN_MARGIN*(1.-trials.floor) for _, value in prefix)
    priority['prefixes'] += 1
    scarce = gains < budget.REQUIRED_WINS
    if protect_schedule and scarce and arm in (budget.MATCHED, budget.PRIMARY):
        counters['stopped'] += 1
        early = budget.search_schedules(trials, reference, commands, prefix, seed,
                                        matched=arm == budget.MATCHED, counters=counters)
        if early or not trials.clean:
            return early
        baseline = getattr(trials, 'program_reference', None)
        return program.nominate(trials, reference, commands, seed, baseline, screening, program_counts)
    early_map, width, _ = maps.nominate(prefix, commands, trials.floor)
    map_supported = bool(early_map and width > 1)
    priority['map_preferred'] += int(map_supported)
    if not map_supported:
        evidence = getattr(trials, 'program_reference', None)
        rules = program.nominate(trials, reference, commands, seed, evidence, screening, program_counts)
        if rules or not trials.clean:
            return rules

    if scarce:
        counters['stopped'] += 1
        if arm in (budget.MATCHED, budget.PRIMARY):
            return budget.search_schedules(trials, reference, commands, prefix, seed,
                                           matched=arm == budget.MATCHED, counters=counters)
        return ()

    start, received = trials.world.spent, len(trials.receipts)
    try:
        records = [*prefix, *gather(widths[budget.PREFIX:])]
        table = maps.nominate(records, commands, trials.floor)[0] if len(records) == planned else ()
        safe = program.prior.DeadlineController(reference)
        values = trials.gather(maps.actor(table, reference) if table else safe, maps.CHECK, 'complete_map_check')
        if table and len(values) == maps.CHECK:
            if mean(value for _, value in values)-trials.floor >= program.live.simple.CHECK_GAIN*(1.-trials.floor):
                return (((program.live.TAG, True, table), ()),)
        return ()
    finally:
        counts['map_charge'] += trials.world.spent-start
        counts['map_trials'] += len(trials.receipts)-received


def evaluate(design, identity, arm, namespace=NAMESPACE):
    priority = dict(prefixes=0, map_preferred=0)
    if arm in (ARMS[-1], PROTECTED_SCHEDULE):
        discover = partial(choose, priority=priority, protect_schedule=arm == PROTECTED_SCHEDULE)
    else:
        discover = program.discover
    with patch.object(program, 'discover', discover):
        result = program.evaluate(design, identity, program.BASE if arm == ARMS[0] else program.RANK, namespace)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['prefix_program_priority'] = priority
    return result


def compare(identity, arms=ARMS):
    family, law, draw = identity
    rows = []
    for arm in arms:
        result = evaluate(PANELS[family], identity, arm)
        trace, = result['arms'].values()
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **trace['program_return_screen'],
                         **trace['prefix_program_priority'], early_gain=trace['scores']['early']['gain'],
                         final_gain=trace['scores']['final']['gain'], final_active=trace['scores']['final']['active'],
                         cumulative_gain=trace['cumulative_gain'], raw_loss=trace['any_raw_loss'],
                         paid_loss=trace['paid_loss'], scope_failure=trace['scope_failure']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--protect-short-schedule', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = ((family, law, draw) for family, laws in ROSTER.items()
             for law, draw in product(laws, range(args.first_draw,args.first_draw+args.draws)))
    arms = (ARMS[0], ARMS[-1], PROTECTED_SCHEDULE) if args.protect_short_schedule else ARMS
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(partial(compare, arms=arms), cases) for row in group])

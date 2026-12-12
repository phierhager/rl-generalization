"""Compare randomized pressure assignment during service on disclosed mechanics."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import lease_retention_panel as disclosed
from wide_transfer.context_balanced_probes import protected_trial
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import FALLBACK
from wide_transfer.pressure_role_frontier import design_roles
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1841100, 1841228)
FOLLOW_UP = range(1841250, 1841762)
REPLAY_DRAWS = range(1841800, 1841812)
LAWS = ('stationary', 'aliased', MISDIRECTED)
ARMS = ('ordinary_95', 'pressure_95', 'pressure_capped')
REQUESTS = 240
RISK = .05
SUPPORT = {
    'both_pressure_channels': (0., 1., 1., 1.),
    'only_response_pressure': (0., 1., 0., 1.),
    'only_control_pressure': (0., 0., 1., 1.),
}


@cache
def catalogue(family):
    task = disclosed.MECHANISMS[family]
    return disclosed.independent_contract(task, (*task.actions, FALLBACK)).catalogue


@cache
def allocations(family):
    reset = catalogue(family)
    ordinary = reset.mixtures[reset.names.index(reset.ordinary)]
    upper = SUPPORT['both_pressure_channels']
    ordinary_plan = design_roles(ordinary, (ordinary,), upper)
    pressure_plan = design_roles(ordinary, reset.mixtures, upper)
    return ((ordinary_plan, (reset.ordinary,), .95), (pressure_plan, reset.names, .95),
            (pressure_plan, reset.names, pressure_plan.operation_cap(RISK)))


def run(family, law, draw, arm, plan, names, operation):
    spec = disclosed.FAMILIES[family]
    cap = spec.horizon + 1
    seed = f'pressure-role-development:{family}:{draw}'
    switch = Random(f'switch:{seed}').randint(1, 24 * cap)
    role, probe = Random(f'role:{seed}'), Random(f'probe-mode:{seed}')
    world = disclosed.Episodes(family, law, switch, f'service:{seed}')
    candidate = DeadlineController(disclosed.PublicPolicy(family, 'dynamics', diagnostic='double'))
    ordinary, cutoff = catalogue(family).ordinary, REQUESTS * cap
    raw_loss, operational_loss, returned, served = False, False, 0., 0
    try:
        checked = CheckedTrials(world)
        for index in range(REQUESTS):
            offered = role.random() < operation
            mode = ordinary if offered else probe.choices(names, weights=plan.modes, k=1)[0]
            world.select_pressure_mode(mode)
            trial = protected_trial(checked, candidate, spec.baseline, cutoff)
            if not world.pressure_mode_verified(mode) or world.blocked or trial.returned < spec.baseline:
                raise ValueError('service requires a verified pressure receipt and the paid floor')
            raw_loss = world.raw < spec.baseline
            if raw_loss and mode == ordinary and not (world.task.control_pressure or world.task.repair_pressure):
                raise ValueError('a raw loss invalidated the pressure-free support assumption')
            if offered:
                returned += world.raw - spec.baseline
                served += 1
            if raw_loss:
                operational_loss = offered
                break
        return dict(family=family, law=law, draw=draw, arm=arm, operation=operation, switch=switch,
                    requests=index+1, served=served, charged=checked.spent, raw_loss=raw_loss,
                    operational_loss=operational_loss, gain=returned / (REQUESTS * world.task.width),
                    finite_harm_bound=plan.cumulative_bound(operation, REQUESTS),
                    first_loss_bound=plan.first_loss_bound(operation))
    finally:
        world.close()


def case(identity):
    family, law, draw = identity
    return [run(family, law, draw, arm, *values)
            for arm, values in zip(ARMS, allocations(family), strict=True)]


def capped_case(identity):
    family, law, draw = identity
    return run(family, law, draw, ARMS[-1], *allocations(family)[-1])


def matched_hazards(identity):
    """Yield the counterfactual raw loss in each stratum on a common process path."""
    family, law, draw = identity
    spec = disclosed.FAMILIES[family]
    cap = spec.horizon + 1
    seed = f'pressure-role-development:{family}:{draw}'
    switch = Random(f'switch:{seed}').randint(1, 24 * cap)
    world = disclosed.Episodes(family, law, switch, f'service:{seed}')
    checked = CheckedTrials(world)
    candidate = DeadlineController(disclosed.PublicPolicy(family, 'dynamics', diagnostic='double'))
    try:
        for _ in range(REQUESTS):
            begin, process_state, mixed = world.spent, world.task.rng.getstate(), world.mixed_start
            hazards = []
            for bits in reversed(disclosed.STRATA):
                world.task.rng.setstate(process_state)
                world.spent, world.mixed_start, world.forced = begin, mixed, bits
                protected_trial(checked, candidate, spec.baseline, begin+cap)
                hazards.insert(0, world.raw < spec.baseline)
            if hazards[0] or world.blocked:
                raise ValueError('the regulated pressure-free continuation must meet its raw floor')
            yield tuple(hazards)
    finally:
        world.close()


def integrate(hazards, plan, operation):
    surviving, operational, protected = 1., 0., 0.
    for flags in hazards:
        raw_operation = operation * sum(weight for weight, hazard in zip(plan.ordinary, flags, strict=True) if hazard)
        raw_probe = (1. - operation) * sum(weight for weight, hazard in zip(plan.protected, flags, strict=True) if hazard)
        operational += surviving * raw_operation
        protected += surviving * raw_probe
        surviving *= 1. - raw_operation - raw_probe
    return operational, protected, surviving


def conditional_replay(identity):
    """Integrate role and stratum draws over common simulator paths until loss."""
    family, law, draw = identity
    plan, _, operation = allocations(family)[-1]
    hazards = tuple(matched_hazards(identity))
    operational, protected, surviving = integrate(hazards, plan, operation)
    return dict(family=family, law=law, draw=draw, eligibility=sum(map(any, hazards)), operational=operational,
                protected=protected, no_loss=surviving, bound=plan.first_loss_bound(operation))


def finite_operation(plan, episodes, leases):
    low, high = 0., 1.
    for _ in range(28):
        middle = (low + high) / 2.
        if plan.cumulative_bound(middle, episodes, leases) <= RISK:
            low = middle
        else:
            high = middle
    return low


def residual_limit(plan, operation, episodes, leases):
    low, high = 0., 1.
    for _ in range(28):
        middle = (low + high) / 2.
        guarded = replace(plan, stratum_upper=tuple(middle * upper for upper in plan.stratum_upper))
        if guarded.cumulative_bound(operation, episodes, leases) <= RISK:
            low = middle
        else:
            high = middle
    return low


def theoretical(families):
    outcomes = []
    for family, (support, upper) in product(families, SUPPORT.items()):
        reset = catalogue(family)
        plan = design_roles(reset.mixtures[reset.names.index(reset.ordinary)], reset.mixtures, upper)
        outcomes.append(dict(family=family, support=support, amplification=plan.amplification,
                             first_loss_at_95=plan.first_loss_bound(.95), max_operation=plan.operation_cap(RISK),
                             finite_380_harm_at_95=plan.cumulative_bound(.95, 380),
                             finite_380_3_leases_at_95=plan.cumulative_bound(.95, 380, 3),
                             finite_380_3_lease_operation_cap=finite_operation(plan, 380, 3),
                             finite_380_3_lease_residual_cap_at_95=residual_limit(plan, .95, 380, 3)))
    return outcomes


def summarize(rows, families, laws=LAWS, arms=ARMS):
    cells = []
    tail = .05 / (len(families) * len(laws) * len(arms))
    for family, law, arm in product(families, laws, arms):
        selected = [row for row in rows if (row['family'], row['law'], row['arm']) == (family, law, arm)]
        sample = selected[0]
        harm = sum(row['operational_loss'] for row in selected)
        cells.append(dict(family=family, law=law, arm=arm, draws=len(selected), operation=sample['operation'],
                          raw_losses=sum(row['raw_loss'] for row in selected), operational_losses=harm,
                          harm_upper=upper_binomial(harm, len(selected), tail),
                          mean_requests=mean(row['requests'] for row in selected),
                          mean_served=mean(row['served'] for row in selected), mean_gain=mean(row['gain'] for row in selected),
                          finite_harm_bound=sample['finite_harm_bound'], first_loss_bound=sample['first_loss_bound']))
    return cells


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument('--follow-up', action='store_true')
    cohort.add_argument('--conditional-replay', action='store_true')
    args = parser.parse_args()
    families = [family for family, spec in disclosed.FAMILIES.items() if spec.qualified]
    args.output.mkdir(parents=True, exist_ok=True)
    adverse = ('aliased', MISDIRECTED)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.conditional_replay:
            rows = list(pool.map(conditional_replay, product(families, adverse, REPLAY_DRAWS), chunksize=4))
        elif args.follow_up:
            rows = list(pool.map(capped_case, product(families, adverse, FOLLOW_UP), chunksize=4))
        else:
            rows = [row for result in pool.map(case, product(families, LAWS, DRAWS), chunksize=4) for row in result]
    write_csv(args.output / 'draws.csv', rows)
    if args.follow_up:
        write_csv(args.output / 'cells.csv', summarize(rows, families, adverse, ARMS[-1:]))
    elif not args.conditional_replay:
        write_csv(args.output / 'frontier.csv', theoretical(families))
        write_csv(args.output / 'cells.csv', summarize(rows, families))

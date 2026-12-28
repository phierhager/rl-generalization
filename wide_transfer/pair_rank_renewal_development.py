"""Compare absolute gain alarms with scheduled challenger evidence after hidden edits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import pair_model_selection_development as selection


ARMS, NAMESPACE = ('absolute_then_compare', 'relative_comparison'), 'disclosed-pair-rank-renewal'
PAIRS = selection.study.ADDITIVE, selection.study.JOINT
BASELINE_CHECKS, BLOCKS, RESETS, MARGIN = 8, 24, 4, .05
live, pair, model = selection.live, selection.live_pair, selection.model


def discover(design, family, seed):
    world = design.Episodes(family, 'stationary', 0, f'{seed}:source')
    original, fitted = model.fit, {}

    def fit(*args):
        result = original(*args)
        if result is not None:
            fitted.update({arm: pair.program(policy) for arm, policy in result[0].items()})
        return result

    try:
        capability = world.pressure_capability()
        reference = design.reference(world)
        trials = live.evidence.Trials(world, capability, 72 * (world.interface.horizon + 1), world.baseline,
                                     lambda _: world.raw)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        with patch.object(world, 'discovery_scope', True), patch.object(model, 'fit', fit):
            rules, _ = pair.nominate(trials, reference, commands, seed, live.HISTORY,
                                     exploration=pair.history.assignment.Repeated, arm=selection.study.JOINT)
        if not trials.clean:
            raise ValueError('discovery must respect the neutral protected reset scope')
        return fitted if rules else {}, world.spent
    finally:
        world.close()


def values(design, family, law, rules, seed, count, switch=0, blocks=1):
    world = design.Episodes(family, law, switch, seed)
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        trials = live.evidence.Trials(world, capability, blocks * count * len(rules) * (world.interface.horizon + 1),
                                     world.baseline, lambda _: world.raw)
        actors = {arm: pair.restore(None, reference, world.interface.horizon, program) for arm, program in rules.items()}
        width = design.ceiling(family, law) - trials.floor
        results = []
        rng = Random(f'{seed}:order')
        with patch.object(world, 'discovery_scope', True):
            for _ in range(blocks):
                start = world.spent
                history = {arm: [] for arm in PAIRS}
                schedule = list(PAIRS) * count
                rng.shuffle(schedule)
                for arm in schedule:
                    observed = trials.gather(actors[arm], 1, 'scheduled_challenger_evidence')
                    if len(observed) != 1:
                        raise ValueError('each ranking block must finish in its protected scope')
                    history[arm].append((observed[0][1] - trials.floor) / width)
                results.append((start, world.spent, {arm: mean(scores) for arm, scores in history.items()}))
        return results, world.spent
    finally:
        world.close()


def evaluate(identity):
    family, law, draw = identity
    design = selection.earlier if family == selection.GRAPH else selection.recent
    seed = f'{NAMESPACE}:{family}:{draw}'
    rules, fitted = discover(design, family, seed)
    base = dict(family=family, law=law, draw=draw, fitting_charge=fitted, pair_available=bool(rules))
    if not rules:
        return [dict(base, rule=rule) for rule in ARMS]
    switch = Random(f'{seed}:clock').randint(7101, 9633)
    stationary, baseline_cost = values(design, family, 'stationary', rules, f'{seed}:initial', BASELINE_CHECKS)
    initial = stationary[0][2]
    incumbent = max(PAIRS, key=initial.__getitem__)
    challenger = next(arm for arm in PAIRS if arm != incumbent)
    neutral, assessed = values(design, family, law, rules, f'{seed}:independent-assessment', 32)
    reported = neutral[0][2]
    monitored, charge = values(design, family, law, rules, f'{seed}:monitor', RESETS, switch, BLOCKS)
    delta = reported[challenger] - reported[incumbent]
    rows = []
    for rule in ARMS:
        triggers, streak, first_start = [], 0, None
        for start, finish, performance in monitored:
            challenger_ahead = performance[challenger] >= performance[incumbent] + MARGIN
            incumbent_declined = initial[incumbent] >= performance[incumbent] + MARGIN
            evidence = challenger_ahead and (rule == 'relative_comparison' or incumbent_declined)
            if evidence and streak == 0:
                first_start = start
            streak = streak + 1 if evidence else 0
            if streak == 2:
                triggers.append((first_start, finish))
        after = [finish - switch for start, finish in triggers if start >= switch]
        before = any(finish < switch for _, finish in triggers)
        deadline = min(after, default=None)
        rows.append(dict(base, rule=rule, switch=switch, incumbent=incumbent, challenger=challenger,
                         initial_charge=baseline_cost, confirmation_charge=charge, assessment_charge=assessed,
                         initial_incumbent=initial[incumbent], open_gain=reported[incumbent], direction=delta,
                         pre_edit_alarm=before, first_full_post_edit=deadline,
                         useful_early=delta >= MARGIN and deadline is not None and deadline <= 8192,
                         useful_late=delta >= MARGIN and deadline is not None and deadline <= 16384,
                         adverse_early=delta <= -MARGIN and deadline is not None and deadline <= 8192))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product((selection.GRAPH, selection.SPECTROMETRY), ('stationary', 'dynamics', 'observation'),
                    range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, cases) for row in group])

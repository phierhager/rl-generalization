"""Transport a learned motion goal across independently estimated observation charts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import event_motion_development as physical
from wide_transfer import event_segmented_feedback as events
from wide_transfer import history_reachable_capture as current
from wide_transfer import motion_chart_alignment as alignment
from wide_transfer import motion_chart_alignment_development as disclosed
from wide_transfer import motion_chart_goal as transport
from wide_transfer import motion_target_geometry as settled
from wide_transfer import reachable_capture as transient
from wide_transfer import reachable_capture_development as layouts


def archived(trials, reference, fitted, count, _records, seed):
    plan, model, valid = fitted
    if not valid:
        return None
    rules, _ = transient.portfolio(trials, reference, plan, count, model, seed)
    return transport.Archive(plan, model, count, rules, trials.world.spent) if rules else None


def repair(trials, reference, fitted, count, records, seed, *, archive):
    plan, model, coordinates = fitted
    mapping = alignment.align(archive.chart, model) if archive is not None else None
    offered = mapping is not None and mapping.supported
    started = trials.world.spent
    rules = transport.recheck(trials, reference, plan, count, model, coordinates, archive, mapping) if offered else ()
    reused = bool(rules)
    recheck_charge = trials.world.spent - started
    if not reused and trials.clean and trials.available() >= transient.feedback.TRAIN + transient.feedback.CHECK:
        observations = tuple(part for episode in events.segments(records, plan.cues) for part in episode)
        rules, _ = current.fit(trials, reference, plan, count, coordinates.chart, model[5], observations, seed)
    return rules, offered, reused, trials.world.spent, trials.world.spent - started, recheck_charge


def assessment(family, law, seed, rules, charge, *, compound=False):
    layout = layouts.fixture(family)
    if compound:
        def episodes(family, law, _switch, seed):
            return disclosed.open_task(family, law, seed, compound=True)[1]

        layout = SimpleNamespace(Episodes=episodes, reference=layout.reference, ceiling=layout.ceiling)
    score = physical.admission
    restorers = {transient.TAG: transient.restore, settled.TAG: settled.restore, current.TAG: current.restore}
    restore = restorers[rules[0][0][0]] if rules else current.restore
    with patch.object(score, 'restore', restore), patch.object(score.pressure, 'RESET_REPEATS', 16):
        return score.admit_and_assess(layout, family, law, seed, rules, charge)


def case(identity):
    family, compound, draw = identity
    stem = f'disclosed-motion-goal-transport:{family}:{draw}'
    prior = disclosed.readouts(family, 'stationary', f'{stem}:before', mixed=True, use_model=archived)
    previous = assessment(family, 'stationary', f'{stem}:before', prior.rules, prior.spent) if prior else None
    resolved = prior is not None and previous['approved']
    records = []
    for arm in ('fresh_goal', 'transported_goal'):
        revised = disclosed.readouts(family, 'observation', f'{stem}:after', compound=compound,
                                    use_model=partial(repair, archive=prior if resolved and arm == 'transported_goal' else None))
        rules, offered, reused, charge, fit, recheck_cost = revised if revised else ((), False, False, 0, None, 0)
        scored = assessment(family, 'observation', f'{stem}:after', rules, charge, compound=compound)
        records.append(dict(family=family, compound=compound, draw=draw, arm=arm, archive=resolved,
                            archive_gain=previous['offered'] if previous else 0., chart=revised is not None,
                            alignment=offered, retained=reused, fit=fit, recharge=recheck_cost,
                            status=scored['audit']['status'], gain=scored['offered'], raw_losses=scored['losses']))
    return records


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (2100839,) if args.smoke else range(2100840, 2100856)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(case, product(layouts.FAMILIES, (False, True), draws), chunksize=1)
                               for row in batch])

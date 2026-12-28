"""Challenge composition of verified individual reply transitions with paired requests."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import aliased_overlap_development as anonymous
from wide_transfer import checked_overlap_development as overlap
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import observed_dynamics_external as mailbox
from wide_transfer import readout_decision_selection as audit
from wide_transfer import reply_composition as composition
from wide_transfer import structure_transport_external as queue


ISOLATED = anonymous.Controller
FIXTURES = {
    'independent_services': (anonymous.Layout, anonymous.disclosure.tasks.OVERLAP, 'stationary'),
    'preemptive_mailbox': (mailbox, mailbox.tasks.MAILBOX, 'observation'),
    'serial_queue': (queue, queue.tasks.QUEUE, 'stationary'),
}
ARMS = 'unrestricted', 'always_serial', 'checked_serial'
PAIR_CHECKS = composition.PAIR_CHECKS


def learn(layout, family, law, seed, arm):
    world = layout.Episodes(family, law, 0, f'{seed}:discovery')
    try:
        reference, cap = layout.reference(world), world.pressure_capability()
        trials = discovery.Trials(world, cap, 26_000, world.baseline, lambda _: world.raw)
        actions = tuple(action for action in cap.allowed_commands if action != reference.fallback)
        with patch.object(world, 'discovery_scope', True):
            sources = cycle.sample(trials, reference, actions, seed, overlap.SOURCE, 'reply_frame')
            frame = overlap.layout(sources, actions)
            if frame is None:
                return (), False, None, None, world.spent
            plan, count = frame
            active = tuple(action for action in actions if action != plan.latch)
            drives = tuple(action for action in active if action != cap.substitute)
            scout = overlap.Pulses(reference, active, plan, f'{seed}:isolated-requests')
            singles = cycle.interventions.histories(trials, scout, overlap.RESPONSE, 'single_replies')
            fitted = anonymous.learn_symbols(singles, plan, drives) if len(singles) == overlap.RESPONSE else None
            if fitted is None:
                return (), False, None, None, world.spent
            reports, lags = fitted
            actor = composition.AdjacentRequests(reference, plan, drives, f'{seed}:adjacent')
            pairs = cycle.interventions.histories(trials, actor, PAIR_CHECKS, 'adjacent_replies')
            if len(pairs) != PAIR_CHECKS:
                return (), False, None, None, world.spent
            solo = composition.contradictions(singles, plan, drives, reports, lags)
            incompatible = tuple(composition.contradictions(pairs[index::2], plan, drives, reports, lags)
                                 for index in (0, 1))
            serial = arm == 'always_serial' or (arm == 'checked_serial' and all(incompatible))
            context = patch.object(anonymous, 'Controller', composition.AnonymousSerial) if serial else nullcontext()
            with context:
                rules, _ = anonymous.fit_goals(trials, reference, plan, count, drives, reports, lags, serial, seed)
            return rules, serial, solo, incompatible, world.spent
    finally:
        world.close()


def case(identity):
    setting, draw = identity
    layout, family, law = FIXTURES[setting]
    seed = f'disclosed-reply-overlap-challenge:{setting}:{draw}'
    rows = []
    for arm in ARMS:
        rules, switched, singles, pairs, charge = learn(layout, family, law, seed, arm)
        implementation = composition.AnonymousSerial if switched else ISOLATED
        with (patch.object(anonymous, 'Controller', implementation), patch.object(audit, 'restore', anonymous.restore),
              patch.object(audit.pressure, 'RESET_REPEATS', 16)):
            result = audit.admit_and_assess(layout, family, law, seed, rules, charge)
        rows.append(dict(setting=setting, draw=draw, arm=arm, use_serial=switched, solo_incompatible=singles,
                         pair_left=pairs[0] if pairs is not None else None,
                         pair_right=pairs[1] if pairs is not None else None,
                         fit=charge, status=result['audit']['status'], offered=result['offered'], raw_losses=result['losses']))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (2101699,) if args.smoke else range(2101700, 2101716)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [record for batch in pool.map(case, product(FIXTURES, draws), chunksize=1)
                               for record in batch])

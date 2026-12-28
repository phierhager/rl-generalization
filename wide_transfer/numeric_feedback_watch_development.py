"""Replay numerical prediction evidence and terminal payouts on matched protected traces."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_json
from wide_transfer import interventional_motion_external_panel as tasks
from wide_transfer import numeric_feedback_candidate as numeric
from wide_transfer import numeric_feedback_transport_development as development
from wide_transfer import predictable_lease_watch as predictable
from wide_transfer import readout_signature_watch as signatures
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.interventional_motion import transitions
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials

DRAWS = tuple(range(1964300, 1964312))
CALIBRATION = 12
AFTER_CHANGE = 12000


def support(trial, control):
    """Compare one-step responses inside the fitted phase before commitment."""
    model = control.model
    rows = transitions(trial)
    counts = matched = 0
    radius = max(2., np.ptp(model.fit[-len(control.options):])*.45)
    if not rows:
        return counts, matched
    state = control.start((rows[0][0],))
    for _, command, after in rows:
        _, speed, previous_speed, ready, previous, finished = state
        new = control.advance(state, command, (after,))
        if finished or ready and command == model.commit:
            break
        if previous in control.options and command in control.options and ready == new[3]:
            features = np.r_[previous_speed, speed, 1., control.options[previous], control.options[command]]
            counts += 1
            matched += abs(float(features@model.fit)-new[1]) <= radius
        state = new
    return counts, int(matched)


def case(identity):
    law, draw = identity
    archive = development.current('stationary', draw+900, 'refit', assess=False)
    if not archive['approved']:
        return dict(law=law, draw=draw, available=False)
    seed = f'checked-numerical-scope-watch:{draw}'
    switch = Random(seed).randrange(6000, 14000)
    world = tasks.Episodes(tasks.WELD, law, switch, seed)
    cap = world.pressure_capability()
    floor = world.baseline
    ordinary = cap.catalogue.ordinary
    actor = numeric.restore(tasks.reference(world), archive['rule'], evidence=True)
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))

    def sample():
        start = world.spent
        trial, raw, used, valid = authenticated_reset(world, reader, actor, ordinary, floor, lambda _:world.raw)
        if not valid:
            raise ValueError('the scope audit needs the independently requested pressure mode')
        return start, raw, used, support(trial, actor.base)

    try:
        initial = [sample() for _ in range(CALIBRATION)]
        if any(evidence[1] < floor for evidence in initial):
            return dict(law=law, draw=draw, available=False)
        initial_raw = [evidence[1] for evidence in initial]
        release = world.spent
        position = release
        data = None
        raw_monitor = predictable.PredictableReturn(release, initial_raw, lambda:position)
        joint_monitor = signatures.SignatureReturn(release, initial_raw, [entry[3] for entry in initial], lambda: (position, data))
        alarms, evidence = {}, []
        while world.spent < switch + AFTER_CHANGE and len(alarms) < 2:
            position, raw, used, data = sample()
            evidence.append((position, used, raw, data))
            if raw < floor:
                alarms.update({name:world.spent for name in ('return', 'joint') if name not in alarms})
                break
            for name, monitor in (('return', raw_monitor), ('joint', joint_monitor)):
                if name not in alarms and monitor.add(raw):
                    alarms[name] = world.spent
        return dict(law=law, draw=draw, available=True, switch=switch, release=release, alarms=alarms,
                    initial=initial, evidence=evidence)
    finally:
        world.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(development.LAWS, DRAWS)
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(case, cases))
    write_json(args.output, results)

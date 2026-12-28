"""Test both post-repair monitors on the same protected, changing observation stream."""

from random import Random

from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_role_guard import guarded_policy
from wide_transfer.scope_shift_monitor import ScopeAudit, ScopeShift
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.withdrawal_change_evidence import WithdrawalChangeEvidence


REQUESTS = 224
EDIT_RANGE = (20, 76)
DETECTION_WINDOW = 128
STALE_PROBABILITY = .40


def edit_time(seed, cap):
    return Random(f'withdrawal-edit:{seed}').randrange(EDIT_RANGE[0] * cap, EDIT_RANGE[1] * cap)


def monitor_results(calibration, outcomes, edit):
    monitors = ScopeShift(calibration), WithdrawalChangeEvidence(calibration)
    alarms = [None, None]
    for index, (_, withdrawn) in enumerate(outcomes):
        for detector, watch in enumerate(monitors):
            if alarms[detector] is None and watch.add(withdrawn):
                alarms[detector] = index
    later = [index for index, (finished, _) in enumerate(outcomes) if finished > edit]
    first = later[0] if later else None
    latest = later[DETECTION_WINDOW - 1] if len(later) >= DETECTION_WINDOW else None
    return dict(alarms=alarms, first_post_edit=first, last_timely=latest)


def trial_log(panel, family, seed, lease, stale):
    world = panel.construct(family, 'dynamics', 0, f'withdrawal-assessment:{seed}')
    horizon = world.interface.horizon
    cap = horizon + 1
    edit = edit_time(seed, cap)
    assignment = Random(f'withdrawal-readout:{seed}')
    masked = False

    def reading():
        if masked and world.spent > edit:
            return world.task.cue('stationary', False)
        return world.read_before_action()

    try:
        reference = DeadlineController(panel.reference(world))
        candidate = guarded_policy(reference, lease, horizon)
        protected = CheckedTrials(EvidenceEpisodes(world, reading))
        outcomes = []
        for _ in range(REQUESTS):
            masked = assignment.random() < STALE_PROBABILITY and stale
            trial = episode(protected, world.spent + cap, candidate)
            if world.blocked or trial.returned < world.interface.fixed_retreat:
                raise ValueError('the drift comparison must remain inside independent physical protection')
            outcomes.append((world.spent, candidate.base.withdrawal(trial) is not None))
        return edit, tuple(outcomes)
    finally:
        world.close()


def assess(panel, family, seed, record, switch):
    repair = record['repair']
    if repair is None or not repair['approved'] or repair['start'] < switch:
        return None
    calibration = ScopeAudit(**repair['scope_audit'])
    lease = next(policy for clock, policy in record['timeline'] if clock == repair['finish'])
    scenarios = {}
    for label in ('stable', 'stale'):
        edit, outcomes = trial_log(panel, family, seed, lease, label == 'stale')
        scenarios[label] = dict(edit=edit, observations=outcomes, **monitor_results(calibration, outcomes, edit))
    return scenarios


def verify(outcome, calibration, eligible, seed, cap):
    if (outcome is not None) != eligible:
        raise ValueError('the monitoring comparison must use a released post-edit controller')
    if outcome is None:
        return
    if set(outcome) != {'stable', 'stale'}:
        raise ValueError('monitor both the stable and stale readout continuations')
    calibration = ScopeAudit(**calibration)
    for data in outcome.values():
        steps = data['observations']
        edit = edit_time(seed, cap)
        ends = [finish for finish, _ in steps]
        costs = [end - start for start, end in zip([0, *ends[:-1]], ends)]
        if (len(steps) != REQUESTS or data['edit'] != edit or any(not 1 <= cost <= cap for cost in costs)
                or any(type(withdrawn) is not bool for _, withdrawn in steps)):
            raise ValueError('the drift assessment changed its observation count, budget or hidden edit')
        result = monitor_results(calibration, steps, edit)
        if any(data[key] != value for key, value in result.items()):
            raise ValueError('the signed observations did not replay the monitor comparison')

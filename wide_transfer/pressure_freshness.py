"""Renew protected pressure evidence at a bounded interaction gap."""

from random import Random

from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.recurrent_failure_budget_development import pressure
from wide_transfer.recurrent_service_online import LeaseMonitor
from wide_transfer.reset_receipt_development import authenticated_pair, authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


TOTAL, GAP = 12288, 2048
BASELINE, RENEW = 'random_pressure', 'bounded_pressure_gap'
ARMS = BASELINE, RENEW


def serve(world, reference, actor, anchor, seed, renew):
    capability = world.pressure_capability()
    catalogue = capability.catalogue
    ordinary = catalogue.ordinary
    horizon = world.interface.horizon + 1
    floor = world.baseline
    account = PayoffObserver(world)
    checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    baseline = DeadlineController(reference)
    observe = LeaseMonitor(anchor, floor, True)
    plan = pressure(catalogue)
    allocation = min(OPERATIONAL, plan.operation_cap(.04))
    roles, order, modes = [Random(f'pressure-age-{purpose}:{seed}') for purpose in ('roles', 'order', 'mode')]
    extra_modes = sorted(set(catalogue.names) - {ordinary})
    Random(f'pressure-age-renewal:{seed}').shuffle(extra_modes)
    entries, next_extra, last_pressure = [], 0, world.spent
    cause = None
    score = lambda _trajectory: world.raw

    while world.spent + 2*horizon <= TOTAL and cause is None:
        start = world.spent
        if world.pressure_capability() != capability:
            cause = 'contract'
            break
        if renew and extra_modes and start - last_pressure >= GAP:
            mode = extra_modes[next_extra % len(extra_modes)]
            _, raw, used, valid = authenticated_reset(world, checked, actor, mode, floor, score)
            if world.spent - start != used:
                raise ValueError('each renewal must charge its authenticated reset')
            entries.append((start, world.spent, world.spent, None, mode, raw, valid, True))
            last_pressure = world.spent
            next_extra += 1
            if not valid or raw < floor:
                cause = 'mode_mismatch' if not valid else 'renewal_loss'
            continue

        operational = roles.random() < allocation
        mode = ordinary if operational else modes.choices(catalogue.names, weights=plan.modes, k=1)[0]
        world.select_pressure_mode(mode)
        try:
            _, raw, control, finished, receipts = authenticated_pair(world, checked, baseline, actor, mode,
                                                                      order.getrandbits(1), score, floor)
        finally:
            world.select_pressure_mode(ordinary)
        valid = bool(receipts) and all(verified for _, verified in receipts)
        entries.append((start, world.spent, finished, operational, mode, raw, valid, False))
        if mode != ordinary:
            last_pressure = world.spent
        if not valid:
            cause = 'mode_mismatch'
        elif raw is not None and raw < floor:
            cause = 'operational_loss' if operational else 'scheduled_pressure_loss'
        elif valid and mode == ordinary:
            cause = observe.alarm(raw, control)

    if world.spent > TOTAL or world.blocked or account.active or account.incomplete:
        raise ValueError('pressure renewal must retain the protected interaction and payout envelope')
    return dict(entries=tuple(entries), withdrawal=world.spent if cause else None, cause=cause,
                paid_loss=any(episode.reward < floor for episode in account.paid), spent=world.spent)

"""Withdraw on a checked motion contradiction and rebind archived roles before refitting."""

from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import budget_clock_watch as clock
from wide_transfer import interventional_motion as motion
from wide_transfer import interventional_motion_rebinding as rekey
from wide_transfer import interventional_motion_source_recovery as source_recovery
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.reset_receipt_development import authenticated_reset


CAUSE = 'motion_contradiction'
BASE_VERIFY = clock.verify_receipt


def contradicts(row, rules):
    _, _, raw_geometry, _, _ = rules[0][0]
    geometry = motion.Geometry(*raw_geometry)
    checker = motion.FrontierPolicy(geometry, None)
    before, command, after = row
    if not before or not after or command not in geometry.commands():
        return False
    return not checker.agrees(geometry.pose(before), geometry.pose(after), command)


def faster_monitor(factory, scope, anchor, floor, enabled, release, current):
    started = None
    original = factory(anchor, floor, enabled, release, lambda: started)

    def alarm(raw, baseline):
        nonlocal started
        started = current()
        if scope(started):
            return CAUSE
        return original.alarm(raw, baseline)

    return SimpleNamespace(alarm=alarm)


def run(world, reference, seed, floor, score, arm, *, build, structural, reuse=True, **kwargs):
    old_pair, old_factory = lifecycle.authenticated_pair, clock.make_monitor
    archived, probe_faults, monitored = None, [], {}
    offering_warm = False

    def fit_reset(native, reader, policy, mode, limit, payout):
        trial, raw, used, verified = authenticated_reset(native, reader, policy, mode, limit, payout)
        if verified and raw < limit:
            probe_faults.append((reader.spent-used, reader.spent, raw))
        return trial, raw, used, verified

    def fitting(native, ref, capability, deadline, label, minimum, payout):
        nonlocal offering_warm
        offering_warm = False
        if archived is None:
            return build(native, ref, capability, deadline, label, minimum, payout)
        start = native.spent
        rules, status, charge = rekey.rebind(native, ref, capability, deadline, label, minimum, payout,
                                              archived, reset=fit_reset)
        if rules is not None or status != 'complete':
            offering_warm = bool(rules)
            receipt = dict(start=start, global_charge=0, scope_charge=0, fit_charge=charge,
                           motion=True, warm_rebind=bool(rules))
            return (((0., motion.TAG, rules),) if rules else ()), status, receipt
        options, status, receipt = build(native, ref, capability, deadline, label, minimum, payout)
        return options, status, dict(receipt, start=start, fit_charge=charge+receipt['fit_charge'], warm_rebind=False)

    def approve(native, reader, ref, capability, proposal, minimum, payout, label, *, reset):
        nonlocal archived
        adopted, receipt = entry.short_admission(native, reader, ref, capability, proposal, minimum, payout,
                                                   label, reset=reset)
        if adopted and reuse:
            rules = proposal[2]
            archived = rules if rules[0][0][0] == motion.TAG else None
        elif offering_warm:
            archived = None
        return adopted, receipt

    def pair(native, reader, ref, policy, mode, first, payout, minimum):
        started = reader.spent
        result = old_pair(native, reader, ref, policy, mode, first, payout, minimum)
        trial, raw, _, _, tickets = result
        if trial is not None and mode == native.pressure_capability().catalogue.ordinary:
            if all(valid for _, valid in tickets) and raw >= minimum:
                active = policy.base
                if isinstance(active, motion.FrontierPolicy):
                    model = active.geometry
                    commands = model.commands()
                    witness = next(((before, action, after) for before, action, after in motion.transitions(trial)
                                    if action in commands
                                    and not active.agrees(model.pose(before), model.pose(after), action)), ())
                    monitored[started] = witness
                else:
                    monitored[started] = ()
        return result

    def monitor(*values):
        return faster_monitor(old_factory, lambda start: monitored[start], *values)

    with (patch.object(lifecycle, 'short_admission', approve),
          patch.object(lifecycle, 'authenticated_pair', pair),
          patch.object(motion, 'authenticated_reset', fit_reset),
          patch.object(clock, 'make_monitor', monitor if structural else old_factory)):
        receipt = clock.run(world, reference, seed, floor, score, arm, build=fitting, **kwargs)
    if not receipt['refused']:
        receipt.update(structural_motion_watch=structural, motion_probes=probe_faults,
                       motion_support=list(monitored.items()))
    return receipt


def verify(receipt, capability, floor, *args):
    if receipt['refused']:
        return BASE_VERIFY(receipt, capability, floor, *args)
    ordinary = capability.catalogue.ordinary
    raw = {start: value for start, _, _, _, value, _ in receipt['monitored']}
    valid = [start for start, _, _, mode, checks in receipt['reset_receipts']
             if mode == ordinary and all(approved for _, approved in checks) and raw[start] >= floor]
    support = dict(receipt['motion_support'])
    if list(support) != valid or len(receipt['motion_support']) != len(valid):
        raise ValueError('structural evidence needs one entry per authenticated ordinary request')
    for start, witness in support.items():
        rules = tuples(live_at(receipt['timeline'], start))
        if witness and not contradicts(witness, rules):
            raise ValueError('a motion alarm requires a measured violation of the current roles')

    losses = [attempt['audit']['start'] for attempt in receipt['attempts']
              if source_recovery.empty_fit_loss(attempt['audit'])]
    if losses != [end for _, end, _ in receipt['motion_probes']] or any(
        not 0 <= start < end or not 0 <= raw < floor for start, end, raw in receipt['motion_probes']
    ):
        raise ValueError('a failed warm probe must keep its charged, raw protected outcome')

    factory = clock.make_monitor
    def monitor(*values):
        return faster_monitor(factory, lambda start: support[start], *values)

    with (patch.object(clock, 'make_monitor', monitor if receipt['structural_motion_watch'] else factory),
          patch.object(entry.receipts, 'verify_admission', source_recovery.verify_entry)):
        return BASE_VERIFY(receipt, capability, floor, *args)

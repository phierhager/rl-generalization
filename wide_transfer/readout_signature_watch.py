"""Watch the support of an admitted readout source alongside its return."""

from bisect import bisect_right
from unittest.mock import patch

from online_split_audit import lower_mean
from wide_transfer import budget_clock_watch as clock
from wide_transfer import contextual_readout_contrasts as pooled
from wide_transfer import persistent_event_recovery as recovery
from wide_transfer import predictable_lease_watch as predictable
from wide_transfer import readout_history_contrasts as history
from wide_transfer import recurrent_failure_budget_development as lifecycle
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer import sequential_readout_entry as sequential
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.persistent_event_feedback import readings


TAGS = frozenset((history.TAG, pooled.TAG, repeated.TAG))
CALIBRATION_TAIL = MONITOR_TAIL / 8


def support(trial, roles):
    """Count complete query windows containing a previously validated response."""
    by_cue = {role.cue: role for role in roles}
    path = readings(trial)
    attempted = matched = 0
    for index, (cue, (_, action, _)) in enumerate(zip(path, trial.trace, strict=True)):
        role = by_cue.get(cue)
        if role and action == role.command and index + max(role.delays) < len(path):
            attempted += 1
            matched += any(path[index + lag] in role.tokens for lag in role.delays)
    return attempted, matched


def fraction(counts):
    attempted, matched = counts
    return matched / attempted if attempted else 0.


def wealth(prior):
    requests = float(prior.requests.wealth.mean()) + 1 / (prior.requests.requests + 1)
    charged = float(prior.clock_wealth.mean()) + (TOTAL - prior.cursor) / prior.mass
    return (requests + charged) / 2


class SignatureReturn:
    def __init__(self, release, ordinary, calibration, current):
        self.priors = (clock.ChargedPrior(release, lower_mean(ordinary, CALIBRATION_TAIL)),
                       clock.ChargedPrior(release, lower_mean(list(map(fraction, calibration)), CALIBRATION_TAIL)))
        self.histories = ([], [])
        self.current = current

    def add(self, raw):
        start, counts = self.current()
        for prior, values, value in zip(self.priors, self.histories, (raw, fraction(counts)), strict=True):
            if values and len(values) % predictable.UPDATE_EVERY == 0:
                prior.anchor = max(prior.anchor, lower_mean(values, CALIBRATION_TAIL))
                prior.requests.anchor = prior.anchor
            prior.add(start, value)
            values.append(value)
        return sum(map(wealth, self.priors)) / 2 >= 2 / MONITOR_TAIL


def run(world, reference, seed, floor, score, arm, *, note=None, **kwargs):
    capability = world.pressure_capability()
    if capability is None:
        return clock.run(world, reference, seed, floor, score, arm, **kwargs)
    ordinary = capability.catalogue.ordinary
    admit, pair, factory = lifecycle.short_admission, lifecycle.authenticated_pair, clock.make_monitor
    entry, calibration, assessed, scoped = {}, {}, [], set()

    def audit(native, checked, reference, capability, proposal, floor, score, seed, *, reset):
        measured = []

        def examine(native, checked, policy, mode, floor, score):
            trial, raw, used, valid = reset(native, checked, policy, mode, floor, score)
            if mode == ordinary and valid and raw >= floor and proposal[2][0][0][0] in TAGS:
                measured.append(support(trial, policy.base.roles))
            return trial, raw, used, valid

        approved, record = admit(native, checked, reference, capability, proposal, floor, score, seed, reset=examine)
        if approved:
            start = record['finish']
            entry[start] = [raw for mode, raw, _, _ in record['entry_evidence'] if mode == ordinary]
            if measured:
                calibration[start] = measured
                scoped.add(approved[1])
        return approved, record

    def observe(native, checked, reference, policy, mode, first, score, floor):
        start = checked.spent
        trial, raw, baseline, end, tickets = pair(native, checked, reference, policy, mode, first, score, floor)
        if policy in scoped and mode == ordinary and all(valid for _, valid in tickets) and raw >= floor:
            assessed.append((start, support(trial, policy.base.roles)))
            if note is not None:
                note(native, trial)
        return trial, raw, baseline, end, tickets

    def attach(anchor, floor, enabled, release, current):
        monitor = factory(anchor, floor, enabled, release, current)
        if release in calibration:
            def scope():
                start, counts = assessed[-1]
                if start != current():
                    raise ValueError('a signature check needs the current protected request')
                return start, counts

            monitor.absolute = SignatureReturn(release, entry[release], calibration[release], scope)
        elif release in entry:
            monitor.absolute = predictable.PredictableReturn(release, entry[release], current)
        return monitor

    with (patch.object(lifecycle, 'short_admission', audit), patch.object(lifecycle, 'authenticated_pair', observe),
          patch.object(clock, 'make_monitor', attach)):
        result = clock.run(world, reference, seed, floor, score, arm, **kwargs)
    if not result['refused']:
        result.update(signature_entry=list(calibration.items()), signature_service=assessed)
    return result


def verify_receipt(receipt, capability, floor, cap, seed, risks, after_loss):
    if 'signature_entry' not in receipt:
        return predictable.verify_receipt(receipt, capability, floor, cap, seed, risks, after_loss)
    launches = {release: receipt['attempts'][index] for release, index, _ in receipt['service']}
    qualified = {release for release, item in launches.items() if item['rules'][0][0][0] in TAGS}
    raw = {start: value for start, _, _, _, value, _ in receipt['monitored']}
    ordinary = capability.catalogue.ordinary
    eligible = [start for start, _, _, mode, checks in receipt['reset_receipts']
                if mode == ordinary and all(valid for _, valid in checks) and raw[start] >= floor]
    due = list(launches)
    calibration, assessed = dict(receipt['signature_entry']), dict(receipt['signature_service'])
    expected = {start for start in eligible if due[bisect_right(due, start) - 1] in qualified}
    if (qualified != calibration.keys() or expected != assessed.keys() or len(calibration) != len(receipt['signature_entry'])
            or len(assessed) != len(receipt['signature_service'])):
        raise ValueError('signature evidence must cover each required authenticated request once')
    counts = [*assessed.values(), *(counts for values in calibration.values() for counts in values)]
    if any(type(attempted) is not int or type(matched) is not int or not 0 <= matched <= attempted < cap
           for attempted, matched in counts):
        raise ValueError('only complete response opportunities support the signature monitor')
    released, requests = iter(launches), iter(eligible)

    def attach(anchor, floor, enabled):
        release = next(released)
        values = [raw for mode, raw, _, _ in launches[release]['audit']['entry_evidence'] if mode == ordinary]
        monitor = clock.make_monitor(anchor, floor, enabled, release, lambda: next(requests))
        if release in calibration:
            if len(values) != len(calibration[release]):
                raise ValueError('independent ordinary admission must supply all signature calibration')

            def scope():
                start = next(requests)
                return start, assessed[start]

            monitor.absolute = SignatureReturn(release, values, calibration[release], scope)
        else:
            monitor.absolute = predictable.PredictableReturn(release, values, lambda: next(requests))
        return monitor

    with patch.object(recovery, 'CumulativeLeaseMonitor', attach):
        sequential.validate(clock.BASE_VERIFY, receipt, capability, floor, cap, seed, risks, after_loss)
    if next(requests, None) is not None:
        raise ValueError('each eligible protected request must update the recorded monitor')

"""Stop ordinary admission at a valid positive-gain crossing."""

from math import log
from random import Random
from unittest.mock import patch

from online_split_audit import log_evidence, lower_mean
from wide_transfer import recurrent_failure_budget_receipts as receipts
from wide_transfer import recurrent_pressure_admission_development as admission
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.recurrent_option_online import GAIN_RESERVE, TAIL


BASE_VERIFY = receipts.verify_admission


def gain_lower(values, floor):
    positive = any(value > 0 for value in values) if floor == 0. else log_evidence(values, floor) > -log(TAIL)
    return max(0., lower_mean(values, TAIL)-floor) if positive else 0.


def schedule(capability, seed):
    modes = list(admission.pressures(capability)[:-1])*admission.RESET_REPEATS
    Random(f'recurrent-short-admission:{seed}').shuffle(modes)
    return (*modes, *([capability.catalogue.ordinary]*GAIN_RESERVE))


def short_admission(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *, reset):
    """Keep all pressure checks and use only fresh payouts for the gain crossing."""
    if minimum is not None:
        raise ValueError('sequential entry requires the registered first-loss lease')
    horizon, start = checked.interface.horizon, checked.spent
    ordinary = capability.catalogue.ordinary
    modes = schedule(capability, seed)
    if start+(horizon+1)*len(modes) > TOTAL:
        return None, dict(start=start, finish=start, status='lease_budget')
    policy = admission.control(reference, horizon, proposal[2], evidence=True)
    evidence, returns = [], []
    status, gain = 'gain_unresolved', 0.
    for mode in modes:
        _, value, used, verified = reset(native, checked, policy, mode, floor, score)
        evidence.append((mode, value, used, verified))
        if not verified:
            status = 'mode_mismatch'
            break
        if value < floor:
            status = 'ordinary_loss' if mode == ordinary else 'probe_loss'
            break
        if mode == ordinary:
            returns.append(value)
            gain = gain_lower(returns, floor)
            if gain > 0.:
                status = 'approved'
                break

    record = dict(start=start, finish=checked.spent, status=status, entry_evidence=evidence,
                  sequential_gain=True)
    if status == 'approved':
        record['certified_gain'] = gain
        anchor = lower_mean(returns, MONITOR_TAIL)
        return (proposal, policy, anchor, TOTAL), record
    if status == 'gain_unresolved':
        record['certified_gain'] = 0.
    return None, record


def verify_admission(audit, capability, floor, cap, seed):
    if not audit.get('sequential_gain'):
        return BASE_VERIFY(audit, capability, floor, cap, seed)
    mode_order = schedule(capability, seed)
    evidence = audit['entry_evidence']
    if not 0 < len(evidence) <= len(mode_order) or audit['finish']-audit['start'] != sum(row[2] for row in evidence):
        raise ValueError('every performed entry reset must charge its actual duration')
    ordinary, returns = capability.catalogue.ordinary, []
    status, stop, gain = 'gain_unresolved', None, 0.
    for index, ((mode, value, interactions, verified), expected) in enumerate(zip(evidence, mode_order), 1):
        if mode != expected or not 0. <= value <= 1. or type(verified) is not bool or not 1 <= interactions <= cap:
            raise ValueError('entry trials must follow the scheduled authenticated reset modes')
        if not verified:
            status, stop = 'mode_mismatch', index
        elif value < floor:
            status, stop = ('ordinary_loss' if mode == ordinary else 'probe_loss'), index
        elif mode == ordinary:
            returns.append(value)
            gain = gain_lower(returns, floor)
            if gain > 0.:
                status, stop = 'approved', index
        if stop is not None:
            break
    if (stop or len(mode_order)) != len(evidence) or status != audit['status']:
        raise ValueError('entry must stop at its first loss, invalid ticket, or positive crossing')
    if status in ('approved', 'gain_unresolved'):
        if audit.get('certified_gain') != gain:
            raise ValueError('the anytime gain bound must reproduce from recorded ordinary evidence')


def validate(verify_receipt, *args):
    with patch.object(receipts, 'verify_admission', verify_admission):
        return verify_receipt(*args)

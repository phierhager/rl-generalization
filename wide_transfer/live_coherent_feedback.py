"""Recertify a learned contextual controller after an unannounced change."""

from itertools import combinations
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import coherent_context_screen as controller
from wide_transfer import coherent_local_repair as discovery
from wide_transfer import discovery_reset_scope_study as scope
from wide_transfer import readout_signature_watch as signature
from wide_transfer import recurrent_failure_budget_development as service
from wide_transfer import recurrent_failure_budget_receipts as receipts
from wide_transfer import recurrent_option_learning as options
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


COLD, REUSE = 'cold_context_fit', 'coherent_archive'
ARMS = COLD, REUSE
FIT_CHARGE = 22528
TRIALS = 4
RETAINED_GAIN = .90


def control(reference, horizon, rules=(), *, evidence=False):
    if rules and rules[0][0][0] == controller.TAG:
        return controller.restore(reference, horizon, rules, evidence=evidence)
    return options.control(reference, horizon, rules, evidence=evidence)


def transformations(rules, commands):
    (tag, mode, routes), empty = rules[0]
    present = {action for _, plan in routes for _, action in plan}
    candidates = [rules]
    for first, second in combinations(sorted(present.intersection(commands)), 2):
        swap = {first:second, second:first}
        updated = tuple((label, tuple((key, swap.get(action, action)) for key, action in plan)) for label, plan in routes)
        candidates.append((((tag, mode, updated), empty),))
    return tuple(dict.fromkeys(candidates))


def assignments(size, seed):
    rng = Random(f'coherent-live-screen:{seed}')
    for _ in range(TRIALS):
        order = list(range(size))
        rng.shuffle(order)
        yield from order


def archive_screen(world, reference, capability, seed, floor, score, candidates):
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = capability.catalogue.ordinary
    actors = [controller.restore(reference, world.interface.horizon, plan, evidence=True) for plan in candidates]
    ledger = []
    with patch.object(world, 'discovery_scope', True):
        for index in assignments(len(candidates), seed):
            _, raw, charge, valid = authenticated_reset(world, reader, actors[index], ordinary, floor, score)
            ledger.append((index, raw, charge, valid))
            if not valid or raw < floor:
                break
    return tuple(ledger)


def select(ledger, size, floor, anchor):
    if len(ledger) != size*TRIALS or any(not valid or raw < floor for _, raw, _, valid in ledger):
        return None
    means = [mean(raw for number, raw, _, _ in ledger if number == index) for index in range(size)]
    strongest = max(range(size), key=means.__getitem__)
    return strongest if means[strongest]-floor >= max(.02, RETAINED_GAIN*anchor) else None


def run(world, reference, seed, floor, score, arm, *, build, **kwargs):
    archived, inspected = None, False

    def admit(native, checked, baseline, capability, proposal, floor, score, seed, *, reset):
        nonlocal archived, inspected
        output, audit = entry.short_admission(native, checked, baseline, capability, proposal, floor, score, seed, reset=reset)
        if output is not None:
            ordinary = capability.catalogue.ordinary
            actual = mean(raw for mode, raw, _, _ in audit['entry_evidence'] if mode == ordinary)
            archived, inspected = (proposal[2], actual-floor), False
        return output, audit

    def propose(local, baseline, capability, deadline, attempt_seed, floor, score):
        nonlocal inspected
        start = local.spent
        metadata = dict(start=start, global_charge=0, scope_charge=0)
        if not scope.available_scope(capability.catalogue):
            return (), 'mode_mismatch', dict(metadata, fit_charge=0)
        if arm == REUSE and archived is not None and not inspected:
            previous, anchor = archived
            candidates = transformations(previous, capability.allowed_commands)
            allowance = (local.interface.horizon+1)*TRIALS*len(candidates)
            if start+allowance <= deadline:
                inspected = True
                ledger = archive_screen(local, baseline, capability, attempt_seed, floor, score, candidates)
                valid = len(ledger) == TRIALS*len(candidates) and all(ok and raw >= floor for _,raw,_,ok in ledger)
                selected = select(ledger, len(candidates), floor, anchor)
                metadata['coherent_repair'] = dict(resets=ledger, selected=selected, anchor=anchor)
                if not valid or selected is not None:
                    chosen = ((0., controller.TAG, candidates[selected]),) if valid else ()
                    return chosen, 'complete' if valid else 'mode_mismatch', dict(metadata, fit_charge=local.spent-start)
        rules, evidence = discovery.fit(local, baseline, capability, floor, score, attempt_seed, deadline, discovery.EDIT)
        fitted = {key:value for key,value in evidence.items() if key not in ('bank', 'screened')}
        choice = ((0., controller.TAG, rules),) if rules else ()
        return (choice, 'complete' if evidence['valid'] else 'mode_mismatch',
                dict(metadata, fit_charge=local.spent-start, coherent_fit=fitted))

    with (patch.multiple(service, FIT_CHARGE=FIT_CHARGE, control=control, short_admission=admit),
          patch.object(entry.admission, 'control', control)):
        return signature.run(world, reference, seed, floor, score, arm, build=propose, **kwargs)


def raw_fit_failure(fitted, floor):
    return (not fitted.get('coherent_fit', {}).get('valid', True)
            or any(not verified or raw < floor for _,raw,_,verified in fitted.get('coherent_repair', {}).get('resets', ())))


def verify(receipt, capability, floor, cap, seed, limits, arm):
    with patch.object(receipts, 'FIT_CHARGE', FIT_CHARGE):
        signature.verify_receipt(receipt, capability, floor, cap, seed, limits, True)
    previous, anchor, inspected = None, None, False
    ordinary = capability.catalogue.ordinary
    for index, attempt in enumerate(receipt['attempts']):
        fitted = attempt['fitted']
        total = fitted.get('coherent_fit', {}).get('charge', 0)
        repair = fitted.get('coherent_repair')
        if repair is not None:
            if arm != REUSE or previous is None or inspected or repair['anchor'] != anchor:
                raise ValueError('a repair screen needs one previously admitted, unchecked plan')
            inspected = True
            candidates = transformations(previous, capability.allowed_commands)
            ledger = repair['resets']
            order = tuple(assignments(len(candidates), f'{seed}:{index}'))
            if not ledger or len(ledger) > len(order) or tuple(row[0] for row in ledger) != order[:len(ledger)]:
                raise ValueError('each archive trial must follow the frozen randomized assignment')
            if any(not 0. <= raw <= 1. or not 1 <= used <= cap or type(valid) is not bool for _,raw,used,valid in ledger):
                raise ValueError('each archive trial must retain its authenticated reset and charge')
            if any(not valid or raw < floor for _,raw,_,valid in ledger[:-1]):
                raise ValueError('a failed raw trial must stop the repair screen immediately')
            if len(ledger) < len(order) and ledger[-1][3] and ledger[-1][1] >= floor:
                raise ValueError('a screen with valid receipts must finish its budgeted candidate cycle')
            chosen = select(ledger, len(candidates), floor, anchor)
            total += sum(used for _,_,used,_ in ledger)
            if chosen != repair['selected'] or (chosen is not None and candidates[chosen] != attempt['rules']):
                raise ValueError('the repaired plan must be the candidate supported by the screen')
        if total != fitted['fit_charge']:
            raise ValueError('every coherent fit or screen reset must be charged to the attempt')
        if raw_fit_failure(fitted, floor) and (attempt['approved'] or attempt['rules'] is not None):
            raise ValueError('invalid discovery evidence cannot support admission')
        if attempt['approved']:
            values = [raw for mode, raw, _, _ in attempt['audit']['entry_evidence'] if mode == ordinary]
            previous, anchor, inspected = attempt['rules'], mean(values)-floor, False

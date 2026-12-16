"""Replay the pressure assay and the independent certificate of its selected repair."""

from dataclasses import asdict

from wide_transfer.allocated_repair_qualification import audit_proof, calibrate, verify_audit
from wide_transfer.context_repair import CONTEXT, proposal
from wide_transfer.decision_history import history_role
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.gain_allocation import ARMS as AUDIT_ARMS, AuditTrace, verify
from wide_transfer.guarded_transfer import SCOPE_EPISODES
from wide_transfer.history_qualification import verify_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.repeat_assurance_repair import ARMS, REVIEW_RESETS, VETO, controller
from wide_transfer.repetition_assay import verify_assay


def revised_audit(review, cap, seed, floor):
    proof, log = review['proof'], review['audit_log']
    records = log['episodes']
    trials = tuple(AuditEpisode(*item[:-2]) for item in records)
    exits = tuple(item[-2] for item in records)
    probabilities = tuple(item[-1] for item in records)
    previous = log['start']
    if previous != review['evidence']['finish'] or not all(type(exit) is bool for exit in exits):
        raise ValueError('the revised audit must begin after independent pressure verification')
    for sample in trials:
        if not 1 <= sample.finished - previous <= cap:
            raise ValueError('the revised candidate audit must charge every complete episode')
        previous = sample.finished
    if previous != review['finish']:
        raise ValueError('revised policy release modified the audit end clock')
    limits = dict(gain_lower=proof['lower_gain'], harm_upper=proof['harm_upper'],
                  exposed_harm_upper=proof['conditional_harm_upper'])
    trace = AuditTrace(trials, probabilities, proof['approved'], proof['rejected_unsafe'],
                       log['first_gain'], log['first_harm'], limits)
    verify(trace, review['assessed_episodes'], f'reaudit:{seed}', floor, AUDIT_TAIL, AUDIT_ARMS[-1], reject_unsafe=True)
    if (audit_proof(trace) != proof or review['approved'] != trace.approved
            or review['scope'] != (asdict(calibrate(trials, exits)) if trace.approved else None)):
        raise ValueError('the revised policy audit did not reproduce its evidence or monitor calibration')


def verify_review(review, reference, interface, original, repair_finished, seed, available_modes, arm):
    if (review is None or tuples(review['original']) != original or review['start'] != repair_finished
            or review['evidence']['start'] != repair_finished):
        raise ValueError('the response assay needs the original guarded policy before its release')
    horizon, floor = interface.horizon, interface.fixed_retreat
    cap = horizon + 1
    modes = tuple(available_modes) if arm == ARMS[-1] else tuple(available_modes[:2])
    evidence = {k: tuples(v) for k, v in review['evidence'].items()}
    policy = controller(reference, original, horizon)
    veto = verify_assay(evidence, policy, f'review:{seed}', floor, TOTAL - REVIEW_RESETS * cap, modes, adaptive=False)
    reserve = min(REVIEW_RESETS, (TOTAL - evidence['finish']) // cap)
    if veto != tuples(review['veto']) or reserve != review['assessed_episodes'] or not evidence['finish'] <= review['finish'] <= TOTAL:
        raise ValueError('a reviewed release must preserve the independent reserved episodes')
    if veto is not None:
        if review['scope_fit'] is not None:
            raise ValueError('a withdrawal veto keeps the original permissions and adds one restriction')
        revised_audit(review, cap, seed, floor)
        return (VETO, original, veto) if review['approved'] else None
    parent = original[1]
    if parent is None or review['proof'] is None:
        if (review['approved'] or any(review[key] is not None for key in ('proof', 'scope_fit', 'scope', 'audit_log'))
                or review['finish'] != evidence['finish']):
            raise ValueError('an unvalidated repeat can only use an independently approved predecessor')
        return None
    old = proposal(reference, parent, (), horizon, False)
    scope = {key: tuples(value) for key, value in review['scope_fit'].items()}
    verify_scope(scope, reference, old, horizon, floor, history_role)
    if (review['audit_log']['start'] != evidence['finish'] + sum(len(trial[1]) + 1 for k in ('scope', 'challenge') for trial in scope[k])
            or review['proof']['scope_episodes'] != SCOPE_EPISODES
            or review['proof']['scope_losses'] != sum(trial[-1] < floor for trial in scope['scope'])
            or review['proof']['scope'] != len({item[:2] for item in scope['permissions'][0]})):
        raise ValueError('the predecessor audit needs metered, independently rebuilt scope evidence')
    pseudo = dict(repair=dict(review, candidate=(parent, ()), scope_audit=review['scope']),
                  budget=dict(audit_episodes=reserve, fit_finished=evidence['finish']))
    verify_audit(pseudo, cap, f'reaudit:{seed}', floor, AUDIT_ARMS[-1], reject_unsafe=True)
    return (CONTEXT, parent, (), False, scope['permissions'], scope['shared']) if review['approved'] else None

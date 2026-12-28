"""Replay command assignments, charged interactions, and fitted response records."""

from collections import Counter, defaultdict
from functools import partial

from wide_transfer.context_balanced_probes import (
    DISCOVERY_RESETS, Assignment, Probe, anticipation, budget_shape, fit_program,
)
from wide_transfer.context_repair import ARMS, CONTEXT, proposal
from wide_transfer.decision_history import MIN_ROUNDS, discover, history_role, probe_actions
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff, restore_trial
from wide_transfer.history_qualification import verify_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.trajectory_screen_development import follows


def replay_trial(record, policy, horizon, floor):
    trial = restore_trial(record)
    if (not 1 <= len(trial.trace) <= horizon or not trial.trace[-1][2].done or trial.returned < floor
            or any(step[2].done for step in trial.trace[:-1]) or not 0 <= record[-1] <= 1
            or not follows(policy, trial)):
        raise ValueError('a context probe omitted its complete protected actions and outcome')
    return len(trial.trace) + 1


def replay_fit(receipt, interface, base, start, seed, spent, limit, stratified):
    horizon, floor = interface.horizon, interface.fixed_retreat
    cap, actions = horizon + 1, probe_actions(interface)
    discovery_limit = limit - MIN_ROUNDS * len(actions) * cap
    discovery = tuples(receipt['discovery'])
    if len(discovery) > DISCOVERY_RESETS:
        raise ValueError('the context learner exceeded its passive discovery allowance')
    for record in discovery:
        if spent + cap > discovery_limit:
            raise ValueError('passive discovery consumed its reserved intervention budget')
        spent += replay_trial(record, base, horizon, floor)
    if (spent != receipt['discovery_end']
            or len(discovery) < DISCOVERY_RESETS and spent + cap <= discovery_limit):
        raise ValueError('the context probe discovery did not reproduce its clock')
    cues, _ = discover(discovery, base, start, 4)
    cues, signals = anticipation(discovery, base, horizon, start, cues)
    cues, rounds = budget_shape(interface, spent, limit, cues)
    if tuples(receipt['selected']) != cues or receipt['rounds'] != rounds:
        raise ValueError('the context trial count changed its reserved budget')
    assignment = Assignment(cues, actions, signals, seed, stratified)
    observations, attempts = defaultdict(list), Counter()
    for (cue, assigned, fold), saved in zip(assignment.schedule(rounds), tuples(receipt['interventions']), strict=True):
        entry, command, half, history, choice, record = saved
        if (entry, command, half) != (cue, assigned, fold) or spent + cap > limit:
            raise ValueError('the recorded trials changed a protected command assignment')
        probe = Probe(base, horizon, start, cue, partial(assignment.draw, cue, assigned, fold))
        spent += replay_trial(record, DeadlineController(probe), horizon, floor)
        if (probe.history, probe.command) != (history, choice):
            raise ValueError('the selected action did not reproduce from its public history')
        attempts[cue] += 1
        if history is not None:
            observations[cue].append((history, choice, record[-1], fold))
    fitted, summary = fit_program(observations, attempts, signals, floor)
    return fitted, summary, spent


def verify_fit(panel, family, law, seed, budget, repair, arm):
    native = panel.construct(family, law, 0, f'verify-context:{seed}')
    try:
        reference = DeadlineController(panel.reference(native))
        interface = native.interface
    finally:
        native.close()
    horizon, floor = interface.horizon, interface.fixed_retreat
    parent = tuples(repair['parent'])
    base = compile_program(reference, parent, horizon) if parent is not None else reference
    fitted, summary, spent = replay_fit(repair['history_log'], interface, base, cutoff(parent) if parent else 0,
                                        seed, repair['history_start'], budget['fit_deadline'], arm != ARMS[0])
    archived = repair['history']
    observed = dict(attempts={int(cue): count for cue, count in archived['attempts'].items()},
                    selected=tuples(archived['selected']))
    candidate = (parent, fitted) if parent is not None or fitted else None
    if (spent != budget['fit_finished'] or summary != observed or candidate != tuples(repair['candidate'])):
        raise ValueError('the context proposal changed the charged or fitted evidence')
    if candidate is None:
        if any(repair[key] is not None for key in ('scope_fit', 'proof', 'audit_log', 'scope_audit')):
            raise ValueError('an unproposed context policy entered scope qualification')
        return None
    repeat = arm == ARMS[-1]
    proposed = proposal(reference, parent, fitted, horizon, repeat)
    receipt = repair['scope_fit']
    receipt = {key: tuples(value) for key, value in receipt.items()}
    verify_scope(receipt, reference, proposed, horizon, floor, history_role)
    audit = repair['audit_log']
    audited = spent + sum(len(record[1]) + 1 for key in ('scope', 'challenge') for record in receipt[key])
    scope_losses = sum(record[-1] < floor for record in receipt['scope'])
    scopes = len({item[:2] for item in receipt['permissions'][0]})
    if audited != audit['start'] or scope_losses != repair['proof']['scope_losses'] or scopes != repair['proof']['scope']:
        raise ValueError('the scope charge or evidence changed before independent auditing')
    if repair['approved']:
        return CONTEXT, parent, fitted, repeat, receipt['permissions'], receipt['shared']
    return None

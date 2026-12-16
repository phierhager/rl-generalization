"""Verify the scope of a response under changing arrival times."""

from collections import Counter

from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import restore_trial, trace_record
from wide_transfer.feedback_role_guard import MINIMUM_ADDITIONAL, ROLE_TRIALS
from wide_transfer.feedback_role_scope import RoleGuard, Scope
from wide_transfer.guarded_transfer import SCOPE_EPISODES, SCOPE_REPEATS
from wide_transfer.trajectory_screen_development import follows
from wide_transfer.transport_learner import CheckedTrials


class HistoryRoleGuard(RoleGuard):
    """Permit a checked response role while retaining adverse exact-time evidence."""

    def __init__(self, reference, proposal, horizon, known, share_roles, role_key):
        super().__init__(reference, proposal, horizon, known, share_roles)
        self.role_key = role_key

    def choice(self, context):
        action, checked, withdrawn = DecisionGuard.choice(self, context)
        if not self.share_roles or not withdrawn or context.withdrawn:
            return action, checked, withdrawn
        proposed = self.proposal.action(context.proposal, context.remaining)
        exact = context.remaining, proposed, context.evidence
        role = self.role_key(self.proposal, context.proposal, proposed, context.evidence)
        if exact not in self.known.vetoed and role in self.known.roles:
            return proposed, True, False
        return action, checked, withdrawn


def response_keys(trial, reference, candidate, role_key):
    observation, reading = trial.observation
    base = reference.representation.start(observation)
    state = candidate.representation.start(observation)
    times, roles = set(), set()
    for remaining, action, outcome in trial.trace:
        if reading is not None and action != reference.action(base, remaining):
            times.add((remaining, action, reading))
            role = role_key(candidate, state, action, reading)
            if role is not None:
                roles.add(role)
        observation, reading = outcome.observation
        base = reference.representation.advance(base, action, observation)
        state = candidate.representation.advance(state, action, observation)
    return times, roles


def identify_scope(samples, reference, candidate, floor, role_key):
    times, roles, veto_times, veto_roles = Counter(), Counter(), set(), set()
    for trial, value in samples:
        exact, portable = response_keys(trial, reference, candidate, role_key)
        if value < floor:
            veto_times.update(exact)
            veto_roles.update(portable)
        else:
            times.update(exact)
            roles.update(portable)
    return Scope(frozenset(key for key, count in times.items() if count >= SCOPE_REPEATS and key not in veto_times),
                 frozenset(key for key, count in roles.items() if count >= SCOPE_REPEATS and key not in veto_roles),
                 frozenset(veto_times))


def guard(reference, candidate, horizon, known, shared, role_key):
    return DeadlineController(HistoryRoleGuard(reference, candidate, horizon, known, shared, role_key))


def sharing_supported(trials, strict, floor):
    return bool(trials and min(value for _, value in trials) >= floor
                and sum(changed_decision(trial, strict) for trial, _ in trials) >= MINIMUM_ADDITIONAL)


def scope_record(known):
    return tuple(tuple(sorted(keys, key=repr)) for keys in (known.time, known.roles, known.vetoed))


def fit_guard(augmented, reference, candidate, horizon, floor, score, role_key):
    checked = CheckedTrials(augmented)
    visible = DeadlineController(DecisionGuard(candidate, candidate, horizon, {}, True))

    def observe(policy):
        trial = episode(checked, checked.spent + horizon + 1, policy)
        return trial, score(trial)

    samples = [observe(visible) for _ in range(SCOPE_EPISODES)]
    known = identify_scope(samples, reference, candidate, floor, role_key)
    strict = guard(reference, candidate, horizon, known, False, role_key)
    challenge = []
    if known.roles:
        broader = guard(reference, candidate, horizon, known, True, role_key)
        world = augmented.environment
        world.set_challenge(True)
        try:
            challenge = [observe(broader) for _ in range(ROLE_TRIALS)]
        finally:
            world.set_challenge(False)
    shared = sharing_supported(challenge, strict, floor)
    fitted = broader if shared else strict
    receipt = dict(scope=tuple(trace_record(*entry) for entry in samples),
                   challenge=tuple(trace_record(*entry) for entry in challenge),
                   shared=shared, permissions=scope_record(known))
    return fitted, receipt


def history_scope(augmented, reference, candidate, horizon, floor, score, role_key):
    fitted, _ = fit_guard(augmented, reference, candidate, horizon, floor, score, role_key)
    return fitted


def verify_scope(receipt, reference, candidate, horizon, floor, role_key):
    samples = [(restore_trial(entry), entry[-1]) for entry in receipt['scope']]
    challenge = [(restore_trial(entry), entry[-1]) for entry in receipt['challenge']]
    known = identify_scope(samples, reference, candidate, floor, role_key)
    strict = guard(reference, candidate, horizon, known, False, role_key)
    visible = DeadlineController(DecisionGuard(candidate, candidate, horizon, {}, True))
    broader = guard(reference, candidate, horizon, known, True, role_key)
    if (len(samples) != SCOPE_EPISODES or len(challenge) != ROLE_TRIALS * bool(known.roles)
            or receipt['permissions'] != scope_record(known)
            or receipt['shared'] != sharing_supported(challenge, strict, floor)):
        raise ValueError('the protected rollouts did not reproduce the historical decision scope')
    if any(not 0 <= value <= 1 or not trial.trace or trial.returned < floor or not trial.trace[-1][2].done
           for trial, value in (*samples, *challenge)):
        raise ValueError('a history scope receipt omitted a complete protected outcome')
    if (any(not follows(visible, trial) for trial, _ in samples)
            or any(not follows(broader, trial) for trial, _ in challenge)):
        raise ValueError('the scope receipt did not execute the checked candidate')

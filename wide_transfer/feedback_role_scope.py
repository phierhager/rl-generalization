"""Check feedback commands across observed times and antecedent decisions."""

from collections import Counter
from dataclasses import dataclass

from wide_transfer.decision_guard import DecisionGuard
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_composition import FollowupDecision, compile_program, trace_record


@dataclass(frozen=True)
class Scope:
    time: frozenset
    roles: frozenset
    vetoed: frozenset


def feedback_key(proposal, state, remaining, action, reading):
    followup = proposal.base
    if isinstance(followup, FollowupDecision) and followup.replacement(state, remaining) == action:
        return state.observation, action, reading, tuple(sorted(state.used))
    return None


def changed_keys(trial, reference, proposal):
    observation, reading = trial.observation
    base = reference.representation.start(observation)
    state = proposal.representation.start(observation)
    time, roles = set(), set()
    for remaining, action, outcome in trial.trace:
        if reading is not None and action != reference.action(base, remaining):
            time.add((remaining, action, reading))
            key = feedback_key(proposal, state, remaining, action, reading)
            if key is not None:
                roles.add(key)
        observation, reading = outcome.observation
        base = reference.representation.advance(base, action, observation)
        state = proposal.representation.advance(state, action, observation)
    return time, roles


def fit(samples, reference, proposal, floor, repeats):
    time, roles = Counter(), Counter()
    vetoed_time, vetoed_roles = set(), set()
    for trial, value in samples:
        exact, broad = changed_keys(trial, reference, proposal)
        if value < floor:
            vetoed_time.update(exact)
            vetoed_roles.update(broad)
        else:
            time.update(exact)
            roles.update(broad)
    return Scope(frozenset(key for key, count in time.items() if count >= repeats and key not in vetoed_time),
                 frozenset(key for key, count in roles.items() if count >= repeats and key not in vetoed_roles),
                 frozenset(vetoed_time))


class RoleGuard(DecisionGuard):
    """Consider a checked cue role only at a follow-up command withheld by time."""

    def __init__(self, reference, proposal, horizon, known, share_roles):
        time = {}
        for remaining, action, reading in known.time:
            time.setdefault((remaining, action), set()).add(reading)
        super().__init__(reference, proposal, horizon, time, True)
        self.known, self.share_roles = known, share_roles

    def choice(self, context):
        action, checked, withdrawn = super().choice(context)
        if not self.share_roles or not withdrawn or context.withdrawn:
            return action, checked, withdrawn
        proposal = self.proposal.action(context.proposal, context.remaining)
        exact = context.remaining, proposal, context.evidence
        role = feedback_key(self.proposal, context.proposal, context.remaining, proposal, context.evidence)
        if exact not in self.known.vetoed and role in self.known.roles:
            return proposal, True, False
        return action, checked, withdrawn


def lease(program, known, share_roles):
    return program, (tuple(sorted(known.time)), tuple(sorted(known.roles)), tuple(sorted(known.vetoed)), share_roles)


def compile_guard(reference, ticket, horizon):
    program, (time, roles, vetoed, share_roles) = ticket
    known = Scope(frozenset(map(tuple, time)), frozenset((cue, act, reading, tuple(prior))
                                                        for cue, act, reading, prior in roles),
                  frozenset(map(tuple, vetoed)))
    return DeadlineController(RoleGuard(reference, compile_program(reference, program, horizon), horizon,
                                        known, share_roles))


def evidence_records(samples):
    return tuple(trace_record(trial, value) for trial, value in samples)

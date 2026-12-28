"""Propose wrapped feedback from checked transitions and repair verified sources."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations
import json
from unittest.mock import patch

from wide_transfer import adaptive_history_planning as scheduler
from wide_transfer import causal_timing_portfolio as timing
from wide_transfer import circular_field_feedback as geometry
from wide_transfer import sequential_readout_entry as entry
from wide_transfer import source_activity_rebinding as source
from wide_transfer import validated_structure_portfolio as structure
from wide_transfer.envelope_learner import DeadlineController


base, credit = source.base, timing.credit
MODE = 'validated_wrapped_coordinate_plan'


def archived_bindings(rules, allowed):
    (tag, mode, commands, model), empty = rules[0]
    if not set(commands) <= set(allowed):
        return ()
    alternatives = [((), rules)]
    bins, _, dynamics, reward, periodic = model
    for first, second in combinations(sorted(commands), 2):
        exchange = {first: second, second: first}
        mapped = tuple(exchange.get(command, command) for command in commands)
        changed = (bins, mapped, dynamics, reward, periodic)
        alternatives.append(((first, second), (((tag, mode, mapped, changed), empty),)))
    return tuple(alternatives) if len(alternatives) <= base.transition.MAX_ALTERNATIVES else ()


def wrapped_proposal(previous, build, arm, model, world, reference, capability, deadline, seed, floor, score):
    histories = []
    reset = credit.authenticated_reset

    def capture(*args, **kwargs):
        trial, value, used, valid = reset(*args, **kwargs)
        if valid and value >= floor:
            readings = (trial.observation[0], *(outcome.observation[0] for _, _, outcome in trial.trace))
            commands = tuple(command for _, command, _ in trial.trace)
            histories.append((readings, commands, value - floor))
        return trial, value, used, valid

    with patch.object(credit, 'authenticated_reset', capture):
        proposals, status, proof = previous(build, arm, model, world, reference, capability,
                                            deadline, seed, floor, score)
    evidence = proof.get('transition_fit', {})
    prior_numeric = proposals and proposals[0][2][0][0][1] in (structure.NUMERIC_MODE, timing.TWO_TICK)
    if (prior_numeric or status != 'complete' or evidence.get('status') not in ('collected', 'state_count')
            or len(histories) != evidence.get('reset_quota', credit.RESETS)
            or not any(gain > 0. for _, _, gain in histories)):
        return proposals, status, proof
    encoded = json.dumps(histories, separators=(',', ':'), allow_nan=False).encode()
    if sha256(encoded).hexdigest() != evidence['fingerprint']:
        raise ValueError('a geometry proposal needs the authenticated trajectory cohort')
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    spec, checks = geometry.fit(histories, commands)
    proof = dict(proof, wrapped_model=checks)
    if not spec:
        return proposals, status, proof
    rules = (((credit.TAG, MODE, commands, spec), ()),)
    return ((0., credit.TAG, rules),), status, proof


@contextmanager
def configured():
    with source.configured():
        previous_build, previous_restore = scheduler.graph_build, credit.restore
        previous_bindings = base.transition.bank
        authorize, verify = entry.short_admission, entry.verify_admission

        def graph(build, arm, model, world, reference, capability, deadline, seed, floor, score):
            return wrapped_proposal(previous_build, build, arm, model, world, reference, capability,
                                    deadline, seed, floor, score)

        def restore(reference, horizon, rules, *, evidence=False):
            if rules[0][0][1] != MODE:
                return previous_restore(reference, horizon, rules, evidence=evidence)
            _, _, commands, model = rules[0][0]
            if model[1] != commands:
                raise ValueError('the authenticated command order must bind the circular model')
            return DeadlineController(geometry.Policy(reference, model, evidence))

        def bindings(rules, allowed):
            return archived_bindings(rules, allowed) if rules[0][0][1] == MODE else previous_bindings(rules, allowed)

        def admit(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *, reset):
            options = native, checked, reference, capability, proposal, floor, score, seed, minimum
            if proposal[2][0][0][1] != MODE:
                return authorize(*options, reset=reset)
            repeats = scheduler.PLANNED_PRESSURE_REPEATS
            with patch.object(entry.admission, 'RESET_REPEATS', repeats):
                policy, receipt = authorize(*options, reset=reset)
            return policy, dict(receipt, wrapped_repeats=repeats)

        def verify_audit(receipt, capability, floor, cap, seed):
            repeats = receipt.get('wrapped_repeats')
            if repeats is None:
                return verify(receipt, capability, floor, cap, seed)
            if repeats != scheduler.PLANNED_PRESSURE_REPEATS:
                raise ValueError('a circular policy needs the planned pressure schedule')
            with patch.object(entry.admission, 'RESET_REPEATS', repeats):
                return verify(receipt, capability, floor, cap, seed)

        with (patch.object(scheduler, 'graph_build', graph), patch.object(credit, 'restore', restore),
              patch.object(base.transition, 'bank', bindings),
              patch.multiple(entry, short_admission=admit, verify_admission=verify_audit)):
            yield

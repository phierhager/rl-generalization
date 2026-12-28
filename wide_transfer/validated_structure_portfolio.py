"""Combine checked local command effects and validated numeric transition fields."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import permutations
import json
from unittest.mock import patch
from weakref import WeakSet

from wide_transfer import adaptive_history_planning as dynamics
from wide_transfer import lagged_transition_evidence as delayed
from wide_transfer import projected_delayed_control as projected
from wide_transfer import ready_set_composition as ready
from wide_transfer import sequential_readout_entry as entry
from wide_transfer import structured_history_portfolio as predecessor
from wide_transfer.envelope_learner import DeadlineController


base = predecessor.base
credit = base.transition.credit
READY_MODE, NUMERIC_MODE = 'checked_ready_sets', 'validated_numeric_transition'
PREVIOUS_GRAPH_BUILD = dynamics.graph_build


def numeric_build(build, arm, model, world, reference, capability, deadline, seed, floor, score):
    reset = credit.authenticated_reset
    records = []

    def capture(*args, **kwargs):
        trial, value, used, valid = reset(*args, **kwargs)
        if valid and value >= floor:
            readings = (trial.observation[0], *(result.observation[0] for _, _, result in trial.trace))
            actions = tuple(command for _, command, _ in trial.trace)
            records.append((readings, actions, value - floor))
        return trial, value, used, valid

    with patch.object(credit, 'authenticated_reset', capture):
        proposals, status, evidence = PREVIOUS_GRAPH_BUILD(build, arm, model, world, reference,
                                                            capability, deadline, seed, floor, score)

    transition = evidence.get('transition_fit', {})
    if (status != 'complete' or transition.get('status') not in ('collected', 'state_count')
            or len(records) != credit.RESETS or len({len(actions) for _, actions, _ in records}) != 1
            or len(records[0][1]) < 4 or not any(gain > 0. for _, _, gain in records)):
        return proposals, status, evidence
    fingerprint = sha256(json.dumps(records, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if fingerprint != transition['fingerprint']:
        raise ValueError('numeric planning must use the same authenticated transition records')
    confirmed, checks = delayed.lag_test(records)
    if not confirmed:
        return proposals, status, evidence
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    table, validation = projected.fit(records, commands)
    if not table:
        return proposals, status, evidence

    labels, actions = zip(*table, strict=True)
    rules = (((credit.TAG, NUMERIC_MODE, labels, (actions,)), ()),)
    return ((0., credit.TAG, rules),), status, dict(evidence, numeric_transition=dict(validation, lag=checks))


def restore_ready(reference, horizon, rules, *, evidence=False):
    _, mode, routes = rules[0][0]
    if mode != READY_MODE:
        return predecessor.restore(reference, horizon, rules, evidence=evidence)
    width, commands = routes[0][1]
    if any(program != (width, commands) for _, program in routes):
        raise ValueError('ready-set routes must share the same authenticated assignment')
    return DeadlineController(ready.Policy(reference, ready.Rule(width, commands), ready.COMPOSE, evidence))


def ready_transformations(rules, allowed):
    (tag, mode, routes), blank = rules[0]
    if mode != READY_MODE:
        return predecessor.transformations(rules, allowed)
    width, commands = routes[0][1]
    known = tuple(command for _, command in commands)
    if not set(known) <= set(allowed):
        return (rules,)
    flags = tuple(flag for flag, _ in commands)
    candidates = []
    for assignment in permutations(known):
        program = width, tuple(zip(flags, assignment, strict=True))
        updated = tuple((label, program) for label, _ in routes)
        candidates.append((((tag, mode, updated), blank),))
    return tuple(candidates)


def ready_scout_eligible(histories, capability, reference):
    starts = {history[0] for history in histories}
    commands = set(capability.allowed_commands) - {capability.substitute, reference.fallback}
    return (len(histories) == base.SCOUT_RESETS and 2 <= len(starts) == len(commands)
            and all(token > 0 and token & (token - 1) == 0 for token in starts)
            and predecessor.history_mode(histories) is None and not dynamics.role_eligibility(histories))


@contextmanager
def configured():
    # Capture the original graph dispatcher before the adaptive layer stores its callbacks.
    with patch.object(dynamics, 'graph_build', numeric_build), predecessor.configured():
        eligible = WeakSet()
        scout, fit = base.scout, base.focused.fit
        restore_credit, bank = credit.restore, base.transition.bank
        authorize, verify = entry.short_admission, entry.verify_admission

        def acquire_scout(world, reference, capability, deadline, seed, floor, score):
            reset = base.authenticated_reset
            histories = []

            def capture(*args, **kwargs):
                trial, value, used, valid = reset(*args, **kwargs)
                if valid and value >= floor:
                    histories.append(predecessor.readings(trial))
                return trial, value, used, valid

            with patch.object(base, 'authenticated_reset', capture):
                branch, ledger = scout(world, reference, capability, deadline, seed, floor, score)
            if branch == 'coherent' and ready_scout_eligible(histories, capability, reference):
                eligible.add(world)
            return branch, ledger

        def fit_ready(world, reference, capability, floor, score, seed, deadline, arm):
            reserve = ready.SCOUTS*(world.interface.horizon + 1) + ready.PROBES*(ready.FOLLOW + 2)
            if world not in eligible or world.spent + reserve > deadline:
                return fit(world, reference, capability, floor, score, seed, deadline, arm)
            rule, charge, valid, scouts, probes = ready.acquire(world, reference, capability, floor, seed)
            proof = dict(valid=valid, charge=charge, reset_checks=len(scouts), effect_probes=len(probes),
                         digest=sha256(repr((scouts, probes, rule)).encode()).hexdigest())
            if not valid:
                return (), proof
            if rule is None:
                rules, fallback = fit(world, reference, capability, floor, score, seed, deadline, arm)
                return rules, dict(fallback, charge=charge + fallback['charge'], ready_set_evidence=proof)
            encoded = rule.width, rule.commands
            routes = tuple((flag, encoded) for flag, _ in rule.commands)
            return (((base.coherent.TAG, READY_MODE, routes), ()),), dict(proof, ready_set=True)

        def restore_transition(reference, horizon, rules, *, evidence=False):
            tag, mode, labels, policy = rules[0][0]
            if (tag, mode) == (credit.TAG, NUMERIC_MODE):
                return DeadlineController(delayed.Feedback(reference, zip(labels, policy[0], strict=True),
                                                            evidence, previous=True))
            return restore_credit(reference, horizon, rules, evidence=evidence)

        def transform_transition(rules, allowed):
            initial = bank(rules, allowed)
            (tag, mode, labels, _), blank = rules[0]
            if mode != NUMERIC_MODE:
                return initial
            updated = []
            for change, candidate in initial:
                if not change:
                    updated.append((change, candidate))
                    continue
                first, second = change
                mapping = {first: second, second: first}
                exchanged = tuple((label, mapping.get(command, command)) for label, command in labels)
                updated.append((change, (((tag, mode, exchanged, candidate[0][0][3]), blank),)))
            return tuple(updated)

        def needs_repeated_pressure(rules):
            return rules[0][0][1] in (READY_MODE, NUMERIC_MODE)

        def audited(native, checked, reference, capability, proposal, floor, score, seed,
                    minimum=None, *, reset):
            if not needs_repeated_pressure(proposal[2]):
                return authorize(native, checked, reference, capability, proposal, floor, score, seed, minimum, reset=reset)
            with patch.object(entry.admission, 'RESET_REPEATS', dynamics.PLANNED_PRESSURE_REPEATS):
                result, receipt = authorize(native, checked, reference, capability, proposal, floor, score,
                                            seed, minimum, reset=reset)
            return result, dict(receipt, checked_structure_pressure=dynamics.PLANNED_PRESSURE_REPEATS)

        def verify_audit(receipt, capability, floor, cap, seed):
            repeats = receipt.get('checked_structure_pressure')
            if repeats is None:
                return verify(receipt, capability, floor, cap, seed)
            if repeats != dynamics.PLANNED_PRESSURE_REPEATS:
                raise ValueError('the structured rule needs its registered pressure schedule')
            with patch.object(entry.admission, 'RESET_REPEATS', repeats):
                return verify(receipt, capability, floor, cap, seed)

        with (patch.object(base, 'scout', acquire_scout), patch.object(base.focused, 'fit', fit_ready),
              patch.object(base.coherent, 'restore', restore_ready),
              patch.object(base.archive, 'transformations', ready_transformations),
              patch.object(credit, 'restore', restore_transition), patch.object(base.transition, 'bank', transform_transition),
              patch.multiple(entry, short_admission=audited, verify_admission=verify_audit)):
            yield

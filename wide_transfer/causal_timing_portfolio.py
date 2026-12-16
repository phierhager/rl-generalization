"""Use checked intervention time for delayed control and reply-dependent choices."""

from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from itertools import combinations
import json
from unittest.mock import patch
from weakref import WeakSet

from wide_transfer import adaptive_history_planning as scheduler
from wide_transfer import budgeted_transition_quota as predecessor
from wide_transfer import delayed_numeric_planning as motion
from wide_transfer import intervention_timing_memory as timing
from wide_transfer import sequential_readout_entry as entry
from wide_transfer import structured_history_portfolio as events
from wide_transfer import validated_structure_portfolio as structure
from wide_transfer.envelope_learner import DeadlineController


base, credit = structure.base, structure.credit
TWO_TICK, RESPONSE = 'validated_two_tick_numeric_plan', 'checked_timing_response'


def timing_opportunity(histories):
    words = Counter(reading for trace in histories for reading in trace)
    if len(histories) != timing.SCOUTS or len(words) != 4:
        return False
    idle, _ = words.most_common(1)[0]
    roles = [timing.roles([tuple(word for word in history if word != candidate) for history in histories])
             for candidate in sorted(set(words) - {idle})]
    return sum(role is not None for role in roles) == 1


def checked_motion(build, arm, model, world, reference, capability, deadline, seed, floor, score, previous):
    reset = credit.authenticated_reset
    histories = []

    def capture(*args, **kwargs):
        trial, value, used, valid = reset(*args, **kwargs)
        if valid and value >= floor:
            readings = (trial.observation[0], *(outcome.observation[0] for _, _, outcome in trial.trace))
            commands = tuple(command for _, command, _ in trial.trace)
            histories.append((readings, commands, value - floor))
        return trial, value, used, valid

    with patch.object(credit, 'authenticated_reset', capture):
        proposals, status, fit = previous(build, arm, model, world, reference, capability,
                                          deadline, seed, floor, score)
    evidence = fit.get('transition_fit', {})
    quota = evidence.get('reset_quota', credit.RESETS)
    lengths = {len(commands) for _, commands, _ in histories}
    if (status != 'complete' or evidence.get('status') not in ('collected', 'state_count')
            or len(histories) != quota or len(lengths) != 1 or min(lengths) < 4
            or not any(gain > 0. for _, _, gain in histories)):
        return proposals, status, fit
    fingerprint = sha256(json.dumps(histories, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    if fingerprint != evidence['fingerprint']:
        raise ValueError('delay selection must use the authenticated quota of trajectory records')
    allowed = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    tables, checks = motion.fit(histories, allowed)
    if not tables:
        return proposals, status, fit
    labels, commands = zip(*tables[motion.BACKUPS[-1]], strict=True)
    rules = (((credit.TAG, TWO_TICK, labels, (commands,)), ()),)
    return ((0., credit.TAG, rules),), status, dict(fit, two_tick_model=checks)


def restore_timing(reference, horizon, rules, *, evidence=False):
    _, mode, routes = rules[0][0]
    if mode != RESPONSE:
        return structure.restore_ready(reference, horizon, rules, evidence=evidence)
    program = routes[0][1]
    if any(candidate != program for _, candidate in routes):
        raise ValueError('the timing routes need a common validated reply interpretation')
    descriptor, choices = program
    return DeadlineController(timing.Policy(reference, timing.Response(*descriptor), choices, timing.TIMING))


def response_transforms(rules, allowed):
    (tag, mode, routes), blank = rules[0]
    if mode != RESPONSE:
        return structure.ready_transformations(rules, allowed)
    response, commands = routes[0][1]
    probe = response[4]
    if not {probe, *commands} <= set(allowed):
        return (rules,)
    candidates = [rules]
    for first, second in combinations(sorted({probe, *commands}), 2):
        exchange = {first: second, second: first}
        updated = (*response[:4], exchange.get(probe, probe), *response[5:])
        program = updated, tuple(exchange.get(command, command) for command in commands)
        candidates.append((((tag, mode, tuple((label, program) for label, _ in routes)), blank),))
    return tuple(dict.fromkeys(candidates))


@contextmanager
def configured():
    with predecessor.configured():
        past_graph, past_scout, past_fit = scheduler.graph_build, base.scout, base.focused.fit
        past_restore, past_bank = credit.restore, base.transition.bank
        past_admit, past_verify = entry.short_admission, entry.verify_admission
        eligible = WeakSet()

        def graph(build, arm, model, world, reference, capability, deadline, seed, floor, score):
            return checked_motion(build, arm, model, world, reference, capability, deadline, seed, floor, score, past_graph)

        def scout(world, reference, capability, deadline, seed, floor, score):
            reset = base.authenticated_reset
            histories = []

            def capture(*args, **kwargs):
                trial, value, used, valid = reset(*args, **kwargs)
                if valid and value >= floor:
                    histories.append(events.readings(trial))
                return trial, value, used, valid

            with patch.object(base, 'authenticated_reset', capture):
                branch, evidence = past_scout(world, reference, capability, deadline, seed, floor, score)
            if (branch == 'coherent' and timing_opportunity(histories)
                    and events.history_mode(histories) is None and not scheduler.role_eligibility(histories)
                    and not structure.ready_scout_eligible(histories, capability, reference)):
                eligible.add(world)
            return branch, evidence

        def fit(world, reference, capability, floor, score, seed, deadline, arm):
            alternatives = set(capability.allowed_commands) - {capability.substitute, reference.fallback}
            reserve = (timing.SCOUTS + timing.PROBES*len(alternatives) + 2*timing.CHECKS + timing.SCREENS) * (
                world.interface.horizon + 1)
            if world not in eligible or len(alternatives) < 3 or world.spent + reserve > deadline:
                return past_fit(world, reference, capability, floor, score, seed, deadline, arm)

            reset = timing.authenticated_reset
            labels = set()
            reference_trials = 0

            def capture(*args, **kwargs):
                nonlocal reference_trials
                trial, value, charge, valid = reset(*args, **kwargs)
                if reference_trials < timing.SCOUTS:
                    if valid and value >= floor:
                        labels.add(timing.token(trial.observation))
                    reference_trials += 1
                return trial, value, charge, valid

            with patch.object(timing, 'authenticated_reset', capture):
                response, acquired, valid, source = timing.acquire(world, reference, capability, floor, seed)
            choices, screened, evidence = None, 0, ()
            if valid and response is not None:
                choices, screened, valid, evidence = timing.screen(world, reference, capability, floor,
                                                                   response, timing.TIMING, seed)
            record = dict(valid=valid, charge=acquired + screened, source_resets=len(source),
                          screening_resets=len(evidence), digest=sha256(repr((source, evidence)).encode()).hexdigest())
            if not valid:
                return (), record
            if choices is None:
                rules, previous = past_fit(world, reference, capability, floor, score, seed, deadline, arm)
                return rules, dict(previous, charge=record['charge'] + previous['charge'], timing_check=record)
            descriptor = (response.idle, response.query, response.commitment, response.reply,
                          response.command, response.split, response.minimum, response.maximum)
            routes = tuple((label, (descriptor, choices)) for label in sorted(labels))
            return (((base.coherent.TAG, RESPONSE, routes), ()),), dict(record, checked_timing=True)

        def restore_credit(reference, horizon, rules, *, evidence=False):
            tag, mode, labels, policy = rules[0][0]
            if (tag, mode) == (credit.TAG, TWO_TICK):
                return DeadlineController(motion.Feedback(reference, zip(labels, policy[0], strict=True),
                                                           evidence, previous=True))
            return past_restore(reference, horizon, rules, evidence=evidence)

        def transition_bank(rules, allowed):
            candidates = past_bank(rules, allowed)
            (tag, mode, labels, _), blank = rules[0]
            if mode != TWO_TICK:
                return candidates
            updated = []
            for changed, candidate in candidates:
                if not changed:
                    updated.append((changed, candidate))
                    continue
                left, right = changed
                remap = {left: right, right: left}
                remapped = tuple((reading, remap.get(first, first), remap.get(second, second))
                                 for reading, first, second in labels)
                updated.append((changed, (((tag, mode, remapped, candidate[0][0][3]), blank),)))
            return tuple(updated)

        def audit(native, checked, reference, capability, proposal, floor, score, seed,
                  minimum=None, *, reset):
            if proposal[2][0][0][1] not in (RESPONSE, TWO_TICK):
                return past_admit(native, checked, reference, capability, proposal, floor, score, seed,
                                  minimum, reset=reset)
            with patch.object(entry.admission, 'RESET_REPEATS', scheduler.PLANNED_PRESSURE_REPEATS):
                result, receipt = past_admit(native, checked, reference, capability, proposal, floor, score,
                                             seed, minimum, reset=reset)
            return result, dict(receipt, timing_pressure=scheduler.PLANNED_PRESSURE_REPEATS)

        def verify_audit(receipt, capability, floor, cap, seed):
            repeats = receipt.get('timing_pressure')
            if repeats is None:
                return past_verify(receipt, capability, floor, cap, seed)
            if repeats != scheduler.PLANNED_PRESSURE_REPEATS:
                raise ValueError('the timing model must use its registered pressure checks')
            with patch.object(entry.admission, 'RESET_REPEATS', repeats):
                return past_verify(receipt, capability, floor, cap, seed)

        with (patch.object(scheduler, 'graph_build', graph), patch.object(base, 'scout', scout),
              patch.object(base.focused, 'fit', fit), patch.object(base.coherent, 'restore', restore_timing),
              patch.object(base.archive, 'transformations', response_transforms),
              patch.object(base.transition, 'bank', transition_bank), patch.object(credit, 'restore', restore_credit),
              patch.multiple(entry, short_admission=audit, verify_admission=verify_audit)):
            yield

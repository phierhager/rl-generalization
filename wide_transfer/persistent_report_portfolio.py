"""Add checked categorical filtering to the live portfolio and test archived bindings."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import astuple
from hashlib import sha256
from itertools import permutations
from math import perm
from unittest.mock import patch
from weakref import WeakSet

from wide_transfer import exclusive_preview_portfolio as predecessor
from wide_transfer import persistent_report_filter as filter_model
from wide_transfer import sequential_readout_entry as admission
from wide_transfer.adaptive_history_planning import PLANNED_PRESSURE_REPEATS
from wide_transfer.envelope_learner import DeadlineController


base = predecessor.base
MODE = 'checked_persistent_report_filter'


def candidate_cadence(histories):
    if len(histories) != filter_model.SCOUTS or len({len(row) for row in histories}) != 1:
        return False
    length = len(histories[0])
    for period in range(5, min(37, length//3 + 1)):
        if length % period:
            continue
        counts = tuple(Counter(word for row in histories for word in row[phase::period]) for phase in range(period))
        strongest = tuple(items.most_common(1)[0] for items in counts)
        if any(value < .6 * counts[index].total() for index, (_, value) in enumerate(strongest)):
            continue
        template = tuple(word for word, _ in strongest)
        _, commit = filter_model.cycle((template*(length//period),))
        if commit is None:
            continue
        passive = set(template)
        in_window = {word for phase in range(1, commit) for word in counts[phase] if word not in passive}
        if 2 <= len(in_window) <= 6:
            return True
    return False


def choices_for_source(source, count):
    size = len(source.vocabulary)
    groups = max(1, len(source.conditioning))
    return perm(count, size) * size**(groups - 1)


def restore_filter(reference, rules):
    _, _, routes = rules[0][0]
    encoded, mapping = routes[0][1]
    if any(other != (encoded, mapping) for _, other in routes):
        raise ValueError('a report filter needs one verified source and its command binding')
    source = filter_model.Source(*encoded)
    return DeadlineController(filter_model.Policy(reference, source.period, source.commit, source.producer,
                                                 source, mapping, filter_model.FILTER))


def filter_transforms(rules, allowed):
    (tag, mode, routes), empty = rules[0]
    encoded, mapping = routes[0][1]
    commands = tuple(sorted({command for row in mapping for command in row}))
    if not set(commands) <= set(allowed):
        return (rules,)
    variants = [rules]
    for revised in permutations(commands):
        exchange = dict(zip(commands, revised, strict=True))
        changed = tuple(tuple(exchange[command] for command in row) for row in mapping)
        program = encoded, changed
        variants.append((((tag, mode, tuple((label, program) for label, _ in routes)), empty),))
    return tuple(dict.fromkeys(variants))


@contextmanager
def configured():
    with predecessor.configured():
        previous_scout, previous_fit = base.scout, base.focused.fit
        previous_restore, previous_transforms = base.coherent.restore, base.archive.transformations
        previous_admit, previous_verify = admission.short_admission, admission.verify_admission
        eligible = WeakSet()

        def scout(world, reference, capability, deadline, seed, floor, score):
            histories = []
            reset = base.authenticated_reset

            def capture(*args, **kwargs):
                trial, value, charge, valid = reset(*args, **kwargs)
                if valid and value >= floor:
                    histories.append(filter_model.readings(trial))
                return trial, value, charge, valid

            with patch.object(base, 'authenticated_reset', capture):
                branch, evidence = previous_scout(world, reference, capability, deadline, seed, floor, score)
            if branch == 'coherent' and candidate_cadence(histories):
                eligible.add(world)
            return branch, evidence

        def fit(world, reference, capability, floor, score, seed, deadline, arm):
            cap = world.interface.horizon + 1
            commands = set(capability.allowed_commands) - {reference.fallback, capability.substitute}
            reserve = (filter_model.SCOUTS + filter_model.SOURCES*len(commands) + 2*filter_model.CHECKS) * cap
            if world not in eligible or world.spent + reserve > deadline:
                return previous_fit(world, reference, capability, floor, score, seed, deadline, arm)
            labels = []
            scout_calls = 0
            reset = filter_model.authenticated_reset

            def record_start(*args, **kwargs):
                nonlocal scout_calls
                trial, value, charge, valid = reset(*args, **kwargs)
                if valid and value >= floor and scout_calls < filter_model.SCOUTS:
                    labels.append(filter_model.token(trial.observation))
                scout_calls += 1
                return trial, value, charge, valid

            with patch.object(filter_model, 'authenticated_reset', record_start):
                source, acquisition, valid, source_trials = filter_model.acquire(world, reference, capability, floor, seed)
            mapping, screening, screen_trials = (), 0, ()
            if source is not None and valid:
                mapping_cost = choices_for_source(source, len(commands)) * filter_model.MAP_RESETS * cap
                if world.spent + mapping_cost <= deadline:
                    mapping, screening, valid, screen_trials = filter_model.map_commands(world, reference, capability,
                                                                                        floor, source, seed)
            proof = dict(valid=valid, charge=acquisition + screening, checked_filter=bool(mapping),
                         source_lift=source.validation_lift if source else None,
                         filter_digest=sha256(repr((source, source_trials, mapping, screen_trials)).encode()).hexdigest())
            if not valid:
                return (), proof
            if not mapping:
                rules, earlier = previous_fit(world, reference, capability, floor, score, seed, deadline, arm)
                return rules, dict(earlier, charge=earlier['charge'] + proof['charge'], filter_check=proof)
            program = astuple(source), mapping
            routes = tuple((label, program) for label in sorted(set(labels)))
            return (((base.coherent.TAG, MODE, routes), ()),), proof

        def restore(reference, horizon, rules, *, evidence=False):
            if rules[0][0][1] == MODE:
                return restore_filter(reference, rules)
            return previous_restore(reference, horizon, rules, evidence=evidence)

        def transforms(rules, allowed):
            if rules[0][0][1] == MODE:
                return filter_transforms(rules, allowed)
            return previous_transforms(rules, allowed)

        def admit(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *, reset):
            if proposal[2][0][0][1] != MODE:
                return previous_admit(native, checked, reference, capability, proposal, floor, score, seed,
                                      minimum, reset=reset)
            repeats = PLANNED_PRESSURE_REPEATS
            with patch.object(admission.admission, 'RESET_REPEATS', repeats):
                result, receipt = previous_admit(native, checked, reference, capability, proposal, floor, score, seed,
                                                 minimum, reset=reset)
            return result, dict(receipt, filter_repeats=repeats)

        def verify(receipt, capability, floor, cap, seed):
            repeats = receipt.get('filter_repeats')
            if repeats is None:
                return previous_verify(receipt, capability, floor, cap, seed)
            if repeats != PLANNED_PRESSURE_REPEATS:
                raise ValueError('persistent report filters need the registered pressure checks')
            with patch.object(admission.admission, 'RESET_REPEATS', repeats):
                return previous_verify(receipt, capability, floor, cap, seed)

        with (patch.object(base, 'scout', scout), patch.object(base.focused, 'fit', fit),
              patch.object(base.coherent, 'restore', restore), patch.object(base.archive, 'transformations', transforms),
              patch.multiple(admission, short_admission=admit, verify_admission=verify)):
            yield

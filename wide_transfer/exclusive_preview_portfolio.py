"""Offer a checked compatible plan through the existing live learner."""

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from itertools import islice
from random import Random
from statistics import mean
from unittest.mock import patch
from weakref import WeakSet

from wide_transfer import causal_timing_portfolio as predecessor
from wide_transfer import exclusive_preview as preview
from wide_transfer import pending_event_study as screen
from wide_transfer import sequential_readout_entry as admission
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.recurrent_interface_invariance import Reference
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


base = predecessor.base
MODE = 'checked_compatible_catalogue'


def public_history(trial):
    return trial.observation[0], *(result.observation[0] for _, _, result in trial.trace[:-1])


def acquire(world, reference, capability, floor, score, seed):
    start = world.spent
    ordinary = capability.catalogue.ordinary
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    passive = DeadlineController(Reference(reference, lambda reading: reading[0]))
    histories, receipts, screens = [], [], []
    valid, selected, bank = True, None, ()

    with patch.object(world, 'discovery_scope', True):
        for _ in range(screen.SCOUTS):
            trial, value, charge, accepted = authenticated_reset(world, reader, passive, ordinary, floor, score)
            receipts.append((value, charge, accepted))
            valid = accepted and value >= floor
            if not valid:
                break
            histories.append(public_history(trial))
        if valid:
            bank = tuple(islice(preview.candidate_bank(histories, commands, ordered=True), preview.MAX_PROGRAMS))
        if bank:
            actors = [DeadlineController(preview.Policy(reference, program, True)) for program in bank]
            rng = Random(f'{seed}:screen')
            results, assignment = defaultdict(list), []
            for _ in range(screen.SCREEN):
                if not assignment:
                    assignment = list(range(len(actors)))
                    rng.shuffle(assignment)
                index = assignment.pop()
                _, value, charge, accepted = authenticated_reset(world, reader, actors[index], ordinary, floor, score)
                screens.append((index, value, charge, accepted))
                valid = accepted and value >= floor
                if not valid:
                    break
                results[index].append(value)
            if valid:
                best = max(results, key=lambda index: (mean(results[index]), -index))
                if mean(results[best]) > floor:
                    selected = best

    charged = world.spent - start
    if charged != sum(row[-2] for row in (*receipts, *screens)) or any(world.discovery_strata):
        raise ValueError('every catalogue proposal must use charged, authenticated discovery evidence')
    evidence = dict(valid=valid, charge=charged, catalogue_size=len(bank), selected=selected,
                    discovery_resets=len(receipts), screen_resets=len(screens),
                    catalogue_digest=sha256(repr((histories, receipts, bank, screens)).encode()).hexdigest())
    if selected is None:
        return (), evidence
    program = bank[selected], commands
    routes = tuple((label, program) for label in sorted({history[0] for history in histories}))
    return (((base.coherent.TAG, MODE, routes), ()),), evidence


def restore_catalogue(reference, rules, evidence):
    _, _, routes = rules[0][0]
    program, commands = routes[0][1]
    if any(other != (program, commands) for _, other in routes):
        raise ValueError('a compatible catalogue needs one shared decision program')
    return DeadlineController(preview.Policy(reference, program, evidence))


def catalogue_transforms(rules, allowed):
    (tag, mode, routes), empty = rules[0]
    program, commands = routes[0][1]
    idle, requests, fields, binding, composed = program
    first, second = binding
    if fields[0] == preview.ASSIGNMENT:
        options = (binding, (second, first)) if set(binding) <= set(allowed) else (binding,)
    else:
        options = (binding, *((command, second) for command in commands if command != first and command in allowed))
    return tuple((((tag, mode, tuple((label, ((idle, requests, fields, option, composed), commands))
                                    for label, _ in routes)), empty),) for option in options)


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
                    histories.append(public_history(trial))
                return trial, value, charge, valid

            with patch.object(base, 'authenticated_reset', capture):
                branch, evidence = previous_scout(world, reference, capability, deadline, seed, floor, score)
            if branch == 'coherent' and len(histories) == screen.SCOUTS:
                parsed = preview.split_reports(histories)
                if parsed is not None and next(preview.decoders(parsed[2]), None) is not None:
                    eligible.add(world)
            return branch, evidence

        def fit(world, reference, capability, floor, score, seed, deadline, arm):
            reserve = (screen.SCOUTS + screen.SCREEN) * (world.interface.horizon + 1)
            if world not in eligible or world.spent + reserve > deadline:
                return previous_fit(world, reference, capability, floor, score, seed, deadline, arm)
            rules, evidence = acquire(world, reference, capability, floor, score, seed)
            if not rules and evidence['valid']:
                rules, previous = previous_fit(world, reference, capability, floor, score, seed, deadline, arm)
                return rules, dict(previous, charge=previous['charge'] + evidence['charge'], catalogue_check=evidence)
            return rules, evidence

        def restore(reference, horizon, rules, *, evidence=False):
            if rules[0][0][1] == MODE:
                return restore_catalogue(reference, rules, evidence)
            return previous_restore(reference, horizon, rules, evidence=evidence)

        def transforms(rules, allowed):
            if rules[0][0][1] == MODE:
                return catalogue_transforms(rules, allowed)
            return previous_transforms(rules, allowed)

        def admit(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *, reset):
            if proposal[2][0][0][1] != MODE:
                return previous_admit(native, checked, reference, capability, proposal, floor, score, seed,
                                      minimum, reset=reset)
            repeats = predecessor.scheduler.PLANNED_PRESSURE_REPEATS
            with patch.object(admission.admission, 'RESET_REPEATS', repeats):
                result, evidence = previous_admit(native, checked, reference, capability, proposal, floor, score, seed,
                                                  minimum, reset=reset)
            return result, dict(evidence, catalogue_repeats=repeats)

        def verify(receipt, capability, floor, cap, seed):
            repeats = receipt.get('catalogue_repeats')
            if repeats is None:
                return previous_verify(receipt, capability, floor, cap, seed)
            if repeats != predecessor.scheduler.PLANNED_PRESSURE_REPEATS:
                raise ValueError('compatible policies need the registered pressure checks')
            with patch.object(admission.admission, 'RESET_REPEATS', repeats):
                return previous_verify(receipt, capability, floor, cap, seed)

        with (patch.object(base, 'scout', scout), patch.object(base.focused, 'fit', fit),
              patch.object(base.coherent, 'restore', restore), patch.object(base.archive, 'transformations', transforms),
              patch.multiple(admission, short_admission=admit, verify_admission=verify)):
            yield

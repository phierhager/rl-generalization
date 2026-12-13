"""Select validated history programs within the existing protected learner."""

from contextlib import contextmanager
from itertools import product
from unittest.mock import patch
from weakref import WeakKeyDictionary

from wide_transfer import adaptive_history_planning as previous
from wide_transfer import edited_event_memory as edited
from wide_transfer import relational_preview as relational
from wide_transfer.envelope_learner import DeadlineController


base, ordered = previous.base, previous.ordered
EDIT_MODE, PAIR_MODE = 'checked_edit_accumulator', 'checked_reciprocal_preview'
MODELS = {EDIT_MODE: edited, PAIR_MODE: relational}


def history_mode(histories):
    """Propose a representation only when its observable constraints hold."""
    parsed = relational.split_reports(histories)
    if parsed is not None:
        _, labels, previews = parsed
        if next(relational.decoders(previews, len(labels)), None) is not None:
            return PAIR_MODE
    if any(erase is not None for _, _, _, erase in edited.packet_roles(histories)):
        return EDIT_MODE
    return None


class RoutedHistory(previous.RoutedEvents):
    def __init__(self, reference, programs, evidence, model):
        super().__init__(reference, programs, evidence)
        self.model = model

    def start(self, observation):
        token = observation[0] if self.evidence else observation
        program = self.programmes.get(token)
        if program is None:
            return None, None
        actor = self.model.Policy(self.reference, program, self.evidence)
        return actor, actor.start(observation)


def restore(reference, horizon, rules, *, evidence=False):
    _, mode, programs = rules[0][0]
    if mode in MODELS:
        return DeadlineController(RoutedHistory(reference, programs, evidence, MODELS[mode]))
    return previous.restore(reference, horizon, rules, evidence=evidence)


def transformations(rules, commands):
    (tag, mode, programs), empty = rules[0]
    if mode not in MODELS:
        return previous.transformations(rules, commands)
    program = programs[0][1]
    if any(other != program for _, other in programs):
        raise ValueError('an archived interpretation must be shared across its start readings')

    if mode == EDIT_MODE:
        idle, request, data, erase, assignment, reverse, apply = program
        assignments = (assignment, assignment[::-1]) if set(assignment) <= set(commands) else (assignment,)
        variants = ((idle, request, data, erase, actions, direction, apply)
                    for actions, direction in product(assignments, (reverse, not reverse)))
    else:
        idle, requests, radix, origin, first, second, values = program
        assignments = ((first, second), (second, first)) if {first, second} <= set(commands) else ((first, second),)
        variants = ((idle, requests, radix, origin, left, right, values) for left, right in assignments)

    return tuple((((tag, mode, tuple((label, alternative) for label, _ in programs)), empty),)
                 for alternative in variants)


def readings(trial):
    return (trial.observation[0], *(outcome.observation[0] for _, _, outcome in trial.trace[:-1]))


@contextmanager
def configured():
    with previous.configured():
        modes = WeakKeyDictionary()
        scout, fit_history = base.scout, base.focused.fit

        def checked_scout(world, reference, capability, deadline, seed, floor, score):
            reset = base.authenticated_reset
            histories = []

            def capture(*args, **kwargs):
                trial, value, charge, valid = reset(*args, **kwargs)
                if valid and value >= floor:
                    histories.append(readings(trial))
                return trial, value, charge, valid

            with patch.object(base, 'authenticated_reset', capture):
                branch, ledger = scout(world, reference, capability, deadline, seed, floor, score)
            if branch == 'coherent' and len(histories) == base.SCOUT_RESETS:
                mode = history_mode(histories)
                if mode is not None:
                    modes[world] = mode
            return branch, ledger

        def fit(world, reference, capability, floor, score, seed, deadline, arm):
            mode = modes.get(world)
            if mode is None:
                return fit_history(world, reference, capability, floor, score, seed, deadline, arm)

            reset = ordered.authenticated_reset
            starts = set()
            scouts = 0

            def capture(*args, **kwargs):
                nonlocal scouts
                trial, value, charge, valid = reset(*args, **kwargs)
                if scouts < ordered.pending.SCOUTS:
                    if valid and value >= floor:
                        starts.add(trial.observation[0])
                    scouts += 1
                return trial, value, charge, valid

            with (patch.object(ordered, 'authenticated_reset', capture),
                  patch.object(ordered.pending, 'representation', MODELS[mode])):
                rules, evidence = ordered.fit(world, reference, capability, floor, score, seed, deadline, arm)
            if rules:
                program = rules[0][0][2]
                routes = tuple((label, program) for label in sorted(starts))
                rules = (((base.coherent.TAG, mode, routes), ()),)
            elif evidence['valid'] and evidence.get('scout_resets') == ordered.pending.SCOUTS and not evidence['proposed']:
                rules, fallback = fit_history(world, reference, capability, floor, score, seed, deadline, arm)
                return rules, dict(fallback, charge=evidence['charge'] + fallback['charge'],
                                   rejected_history=mode, history_evidence=evidence)
            return rules, dict(evidence, history_model=mode)

        with (patch.object(base, 'scout', checked_scout), patch.object(base.focused, 'fit', fit),
              patch.object(base.coherent, 'restore', restore),
              patch.object(base.archive, 'transformations', transformations)):
            yield

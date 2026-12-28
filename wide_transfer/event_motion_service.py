"""Compose checked event and history models inside the protected online learner."""

from dataclasses import astuple
from functools import partial
from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import decision_program_portfolio as shared
from wide_transfer import event_motion_observer as history
from wide_transfer import event_segmented_feedback as events
from wide_transfer import motion_target_geometry as geometry
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import trailer_feedback_development as feedback
from wide_transfer import trailer_feedback_service as fitting


MODELS = {events.TAG: events, history.TAG: history, geometry.TAG: geometry}
MOTION = {*MODELS, feedback.TAG}


def program(tag, plan, parameters, bindings, count):
    return (((tag, 'cue', (astuple(plan), parameters, bindings, count)), ()),)


def restore(reference, horizon, rules, *, evidence=False):
    tag, _, payload = rules[0][0]
    if tag not in MODELS:
        return shared.restore(reference, horizon, rules, evidence=evidence)
    boundary, parameters, bindings, count = payload
    controller = MODELS[tag].restore(reference, horizon, (((tag, 'cue', (boundary, parameters, bindings)), ()),),
                                     evidence=evidence)
    controller.base.expected_blocks = count
    return controller


def ordered(cues, tag, parameters):
    if tag == history.TAG:
        encoding = packing.Affine(*parameters[1][0][0])
    else:
        encoding = packing.Affine(*parameters[8:])
    return tuple(sorted(cues, key=lambda cue: int(encoding.decode(np.asarray(cue)))))


def rebound(prior, tag, plan, parameters, count):
    old_tag, _, (boundary, old_parameters, bindings, *blocks) = prior[0][0]
    previous = periods.Calendar(*boundary)
    if len(previous.cues) != len(plan.cues) or (blocks and blocks[0] != count):
        return
    old_goals = dict(bindings)
    choices = tuple(old_goals[cue] for cue in ordered(previous.cues, old_tag, old_parameters))
    new_cues = ordered(plan.cues, tag, parameters)
    for goals in (choices, tuple((0, len(feedback.OFFSETS) + 1 - target) if axis is not None else fragments.REFERENCE
                                 for axis, target in choices)):
        yield program(tag, plan, parameters, tuple(zip(new_cues, goals, strict=True)), count)


def recheck(trials, reference, candidates):
    minimum = trials.floor + fitting.KEEP_FRACTION * (1. - trials.floor)
    for rules in candidates:
        if trials.available() < fitting.MIN_CHECKS or not trials.clean:
            return ()
        actor = restore(reference, trials.span - 1, rules, evidence=True)
        first = trials.sample(actor, 'event_archive_first')
        if first is not None and first[1] >= minimum:
            extra = trials.gather(actor, fitting.MIN_CHECKS - 1, 'event_archive_check')
            if len(extra) == fitting.MIN_CHECKS - 1 and mean((first[1], *(value for _, value in extra))) >= minimum:
                return rules
    return ()


def fit_local(trials, reference, commands, seed, source, archive, *, goal_geometry):
    if not trials.clean or trials.available() < fitting.COLD[1]:
        return (), False
    identified = events.identify(source, commands, verify_cues=True)
    if not identified:
        return (), False
    plan, count = identified
    active = tuple(action for action in commands if action != plan.latch)
    logs = cycle.sample(trials, reference, active, seed, fitting.COLD[1], 'event_motion_source')
    if len(logs) != fitting.COLD[1] or not trials.clean:
        return (), False
    boundary, parameters = events.fit(plan, count, logs, commands)
    tag = events.TAG
    if parameters is None:
        observed = history.fit(plan, count, logs, commands)
        if observed is None:
            return (), False
        boundary, parameters = observed
        tag = history.TAG
    elif goal_geometry and geometry.settled_targets(parameters) is not None:
        tag = geometry.TAG
    if archive:
        retained = recheck(trials, reference, rebound(archive, tag, boundary, parameters, count))
        if retained:
            return retained, True
    if not trials.clean or trials.available() < feedback.TRAIN + feedback.CHECK:
        return (), False
    candidate, _ = events.goals(trials, reference, boundary, count, parameters, seed,
                                controller=MODELS[tag].Controller, tag=tag)
    if not candidate:
        return (), False
    bindings = candidate[0][0][2][2]
    return program(tag, boundary, parameters, bindings, count), False


class Learner(shared.Learner):
    goal_geometry = False

    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] in MODELS:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] in MODELS:
            details['route'] = options[0][2][0][0][0]
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        tag = archive[0][0][0] if archive else None
        if archive and tag not in MOTION:
            return super().discover(trials, reference, commands, idle, seed, archive)
        scout = cycle.discovery.base.exploration.Nonrepeating(commands, fallback=reference.fallback, seed=f'{seed}:graph-source')
        source = cycle.interventions.histories(trials, scout, shared.SOURCE, 'graph_source')
        if len(source) == shared.SOURCE:
            rules, reused = fit_local(trials, reference, commands, seed, source, archive, goal_geometry=self.goal_geometry)
            if rules:
                return rules, dict(graph=False, graph_archive='rebound' if reused else None, graph_tested=1,
                                   structured_candidate=rules[0][0][0])
        cached = shared.reuse_source(cycle.interventions.histories, trials, source)
        with patch.object(cycle.interventions, 'histories', cached):
            return super().discover(trials, reference, commands, idle, seed, None if tag in MODELS else archive)


class GeometryLearner(Learner):
    goal_geometry = True


def valid_events(words, plan, count):
    starts = [age for age, word in enumerate(words) if word in plan.cues]
    if len(starts) != count or starts[0] != 0:
        return False
    return all(8 <= stop - start < plan.period + 3
               for start, stop in zip(starts, (*starts[1:], len(words)), strict=True))


class Renewal(shared.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event_misses = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            changed = policy is not self.last
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if changed:
                self.event_misses = 0
            if isinstance(controller, events.Controller):
                # The parent recognizes the feedback base class and applies a fixed-clock check.
                self.clock_misses = 0
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, _ = cycle.discovery.words_and_commands(trial)
                    matches = valid_events(words, controller.plan, controller.expected_blocks)
                    self.event_misses = 0 if matches else self.event_misses + 1
            return result

        return collect

    def watch_type(self, watch):
        parent = super().watch_type(watch)
        renewal = self

        class Watch(parent):
            def alarm(self, candidate, baseline):
                cause = super().alarm(candidate, baseline)
                if cause is not None:
                    return cause
                if renewal.event_misses >= 2:
                    renewal.event_misses = 0
                    return 'checked_renewal_events_changed'
                return None

        return Watch


def run(*args, probe_pairs=False, goal_geometry=False, **kwargs):
    learner = GeometryLearner if goal_geometry else Learner
    return cycle.run(*args, **kwargs, learner=learner, renewal=partial(Renewal, probe_pairs=probe_pairs),
                     controller=restore)

"""Fit current local motion and check whether archived feedback goals still work."""

from dataclasses import astuple
from functools import partial
from statistics import mean
from unittest.mock import patch

import numpy as np

from wide_transfer import aggregate_fragment_credit as fragments
from wide_transfer import cyclic_motion as periods
from wide_transfer import cyclic_motion_service as cycle
from wide_transfer import packed_motion_recoding as packing
from wide_transfer import public_graph_program_service as previous
from wide_transfer import trailer_coordinate_development as coordinate
from wide_transfer import trailer_feedback_development as feedback


COLD, WARM = (24, 36), (16, 24)
MIN_CHECKS, KEEP_FRACTION = 6, .80


def restore(reference, horizon, rules, *, evidence=False):
    return (feedback.restore if rules[0][0][0] == feedback.TAG else previous.restore)(
        reference, horizon, rules, evidence=evidence)


def fresh_motion(trials, reference, commands, seed, survey):
    source = cycle.sample(trials, reference, commands, seed, survey[0], 'motion_breaks')
    with patch.object(periods, 'within_blocks', coordinate.interior_transitions):
        plan = fragments.calendar(source, commands)
    if plan is None:
        return None, None
    moves = tuple(command for command in commands if command != plan.latch)
    logs = cycle.sample(trials, reference, moves, seed, survey[1], 'moving_states')
    return plan, feedback.fit_motion(plan, logs, commands, affine=True)


def ordered(cues, parameters):
    code = packing.Affine(*parameters[8:]).decode(np.asarray(cues)).tolist()
    return tuple(cue for cue, _ in sorted(zip(cues, code, strict=True), key=lambda item: item[1]))


def archived_goals(archive, plan, parameters):
    boundary, old_params, bindings = archive[0][0][2]
    old = periods.Calendar(*boundary)
    if plan.period != old.period or len(plan.cues) != len(old.cues):
        return
    binding = dict(bindings)
    values = tuple(binding[cue] for cue in ordered(old.cues, old_params))
    current = ordered(plan.cues, parameters)
    for candidates in (values, tuple((0, len(feedback.OFFSETS) + 1 - goal) if source is not None else fragments.REFERENCE
                                     for source, goal in values)):
        specification = astuple(plan), parameters, tuple(zip(current, candidates, strict=True))
        yield (((feedback.TAG, 'cue', specification), ()),)


def recheck(trials, reference, candidates):
    required = trials.floor + KEEP_FRACTION * (1. - trials.floor)
    for rules in candidates:
        if trials.available() < MIN_CHECKS or not trials.clean:
            return ()
        policy = feedback.restore(reference, trials.span - 1, rules, evidence=True)
        first = trials.sample(policy, 'retained_capture_goal')
        if first is None:
            return ()
        if first[1] >= required:
            remaining = trials.gather(policy, MIN_CHECKS - 1, 'retained_goal_check')
            if len(remaining) == MIN_CHECKS - 1 and mean((first[1], *(raw for _, raw in remaining))) >= required:
                return rules
    return ()


class Learner(cycle.Learner):
    def admitted(self, candidate, proof, ordinary, floor):
        super().admitted(candidate, proof, ordinary, floor)
        if candidate[2][0][0][0] == feedback.TAG:
            self.graph_archive = candidate[2]

    def fit(self, world, reference, capability, deadline, seed, floor, score):
        options, status, details = super().fit(world, reference, capability, deadline, seed, floor, score)
        if options and options[0][2][0][0][0] == feedback.TAG:
            details['route'] = feedback.TAG
        return options, status, details

    def discover(self, trials, reference, commands, idle, seed, archive):
        prior = archive if archive and archive[0][0][0] == feedback.TAG else None
        info = dict(graph=False, graph_archive='unresolved' if prior else None, graph_tested=0,
                    feedback_chart=False, feedback_modulus=None)
        plan, parameters = fresh_motion(trials, reference, commands, seed, WARM if prior else COLD)
        info['feedback_chart'] = bool(parameters)
        if not parameters:
            return (), info
        info['feedback_modulus'] = packing.Affine(*parameters[8:]).modulus
        if prior:
            rules = recheck(trials, reference, archived_goals(prior, plan, parameters))
            if rules:
                return rules, dict(info, graph_archive='rebound', graph_tested=1)
        if trials.available() >= feedback.TRAIN + feedback.CHECK and trials.clean:
            learning = feedback.learn_goals(trials, reference, plan, parameters, seed, pooled=False)
            if learning:
                return learning['cue'][0], info
        return (), info


def changed_readout(words, plan):
    cues = set(plan.cues)
    return any((word in cues) != (time % plan.period == 0) for time, word in enumerate(words))


class Renewal(cycle.Renewal):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.changed_clock = 0

    def pair_wrapper(self, pair):
        parent = super().pair_wrapper(pair)

        def collect(native, checked, reference, policy, mode, order, score, floor):
            start = self.world.spent
            result = parent(native, checked, reference, policy, mode, order, score, floor)
            controller = getattr(policy, 'base', None)
            if isinstance(controller, feedback.Controller):
                if policy is not self.last:
                    self.last, self.through = policy, start
                    self.changed_clock = 0
                self.active = checked, policy, score
                trial, _, baseline, _, receipts = result
                if (self.motion_watch and trial is not None and baseline is not None
                        and mode == self.capability.catalogue.ordinary and all(valid for _, valid in receipts)):
                    words, _ = cycle.discovery.words_and_commands(trial)
                    self.changed_clock = self.changed_clock + 1 if changed_readout(words, controller.plan) else 0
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
                if renewal.changed_clock >= 2:
                    renewal.changed_clock = 0
                    return 'feedback_clock_changed'
                return None

        return Watch


run = partial(cycle.run, learner=Learner, renewal=Renewal, controller=restore)

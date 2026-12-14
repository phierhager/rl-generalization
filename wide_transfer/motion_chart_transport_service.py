"""Test checked motion-chart and goal transport inside the monitored learner."""

from contextlib import contextmanager
from functools import partial
from unittest.mock import patch

from wide_transfer import control_history_chart as history
from wide_transfer import control_history_chart_development as protected
from wide_transfer import cyclic_motion as periods
from wide_transfer import event_motion_evidence_budget as evidence
from wide_transfer import event_motion_service as motion
from wide_transfer import history_reachable_capture as masked
from wide_transfer import motion_chart_alignment as alignment
from wide_transfer import motion_chart_goal as goal
from wide_transfer import observed_dynamics_service as existing
from wide_transfer import reachable_capture as transient
from wide_transfer import transported_reply_service as replies


RESTORE = motion.restore
FIT = evidence.short_fit
ADDITIONAL = {transient.TAG: transient, masked.TAG: masked}
UNIFORM, HELD, VERIFY = 18, 12, 6


def with_count(rules, count):
    tag, route, payload = rules[0][0]
    return (((tag, route, (*payload, count)), ()),)


def observe_rules(rules):
    tag, route, payload = rules[0][0]
    return (((tag, route, payload[:-1]), ()),), payload[-1]


def restore_motion(reference, horizon, rules, *, evidence=False):
    tag = rules[0][0][0]
    if tag not in ADDITIONAL:
        return RESTORE(reference, horizon, rules, evidence=evidence)
    compiled, count = observe_rules(rules)
    controller = ADDITIONAL[tag].restore(reference, horizon, compiled, evidence=evidence)
    controller.base.expected_blocks = count
    return controller


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] in ADDITIONAL:
        return restore_motion(reference, horizon, rules, evidence=evidence)
    return existing.restore(reference, horizon, rules, evidence=evidence)


def try_archived(trials, reference, plan, count, model, coordinates, archive):
    if not archive or archive[0][0][0] not in (motion.geometry.TAG, transient.TAG):
        return ()
    rules, old_count = observe_rules(archive)
    layout, earlier, *_ = rules[0][0][2]
    captured = goal.Archive(periods.Calendar(*layout), earlier, old_count, rules)
    map_chart = alignment.align(earlier, model)
    if map_chart is None or not map_chart.supported:
        return ()
    return goal.recheck(trials, reference, plan, count, model, coordinates, captured, map_chart)


def fragments(histories, plan):
    return tuple(part for episode in motion.events.segments(histories, plan.cues) for part in episode)


def fit_masked(trials, reference, plan, count, allowed, active, logs, checks, archive, seed):
    chart, uniform = history.models(plan, logs, active, previous_action=True)
    verified = history.samples(fragments(checks, plan), plan, active, 8)
    recorded = fragments(logs, plan)
    if chart is not None and uniform <= .10 and len(verified[0]) >= 32:
        controlled = chart.error(verified)
        converted = masked.coordinate_model(chart, active, plan, recorded) if controlled <= .10 else None
        if converted is not None:
            coordinates, model = converted
            retained = try_archived(trials, reference, plan, count, model, coordinates, archive)
            if retained:
                return with_count(retained, count), True
            simple, error = history.models(plan, logs, active, previous_action=False)
            if simple is not None and uniform <= .5 * error and controlled <= .5 * simple.error(verified):
                if trials.clean and trials.available() >= transient.feedback.TRAIN + transient.feedback.CHECK:
                    fitted, _ = masked.fit(trials, reference, plan, count, chart, active, recorded, seed)
                    return (with_count(fitted, count), False) if fitted else ((), False)
    established = motion.history.fit(plan, count, logs, allowed)
    if established is None or not evidence.chart_check(established[0], count, checks, allowed,
                                                       established[1], motion.history.TAG):
        return (), False
    boundary, model = established
    return fit_capture(trials, reference, boundary, count, model, motion.history.TAG, seed, archive)


def fit_capture(trials, reference, boundary, count, model, tag, seed, archive):
    if archive and archive[0][0][0] in (motion.events.TAG, motion.geometry.TAG, motion.history.TAG):
        retained = motion.recheck(trials, reference, motion.rebound(archive, tag, boundary, model, count))
        if retained:
            return retained, True
    if not trials.clean or trials.available() < transient.feedback.TRAIN + transient.feedback.CHECK:
        return (), False
    if tag == motion.geometry.TAG:
        rules, _ = transient.portfolio(trials, reference, boundary, count, model, seed)
    else:
        rules, _ = motion.events.goals(trials, reference, boundary, count, model, seed,
                                        controller=motion.MODELS[tag].Controller, tag=tag)
    return (with_count(rules, count), False) if rules else ((), False)


def short_archive(trials, reference, commands, seed, plan, count, active, logs, archive):
    if not archive or archive[0][0][0] not in (motion.events.TAG, motion.geometry.TAG, motion.history.TAG):
        return ()
    target = evidence.target_model(plan, count, logs, commands)
    if target is None or trials.available() < VERIFY + motion.fitting.MIN_CHECKS:
        return ()
    boundary, model, tag = target
    tester = protected.HeldCommand(active, reference.fallback, 4, f'{seed}:motion-short-check')
    fresh = motion.cycle.interventions.histories(trials, tester, VERIFY, 'motion_short_held_check')
    if not trials.clean or not evidence.chart_check(boundary, count, fresh, commands, model, tag):
        return ()
    return motion.recheck(trials, reference, motion.rebound(archive, tag, boundary, model, count))


def fit_local(trials, reference, commands, seed, source, archive, *, goal_geometry, fast_archive=False):
    if not goal_geometry:
        return FIT(trials, reference, commands, seed, source, archive, goal_geometry=goal_geometry)
    if not trials.clean or trials.available() < UNIFORM + HELD + VERIFY:
        return (), False
    identified = motion.events.identify(source, commands, verify_cues=True)
    if identified is None:
        return (), False
    plan, count = identified
    active = tuple(action for action in commands if action != plan.latch)
    logs = motion.cycle.sample(trials, reference, active, seed, UNIFORM, 'event_motion_source')
    if fast_archive and len(logs) == UNIFORM and trials.clean:
        retained = short_archive(trials, reference, commands, seed, plan, count, active, logs, archive)
        if retained:
            return retained, True
    held = protected.HeldCommand(active, reference.fallback, 4, f'{seed}:motion-held-source')
    logs += motion.cycle.interventions.histories(trials, held, HELD, 'motion_held_source')
    tester = protected.HeldCommand(active, reference.fallback, 4, f'{seed}:motion-held-check')
    checks = motion.cycle.interventions.histories(trials, tester, VERIFY, 'motion_held_check')
    if len(logs) != UNIFORM + HELD or len(checks) != VERIFY or not trials.clean:
        return (), False
    boundary, model = motion.events.fit(plan, count, logs, commands)
    if model is not None and evidence.chart_check(boundary, count, checks, commands, model, motion.events.TAG):
        tag = motion.geometry.TAG if motion.geometry.settled_targets(model) is not None else motion.events.TAG
        return fit_capture(trials, reference, boundary, count, model, tag, seed, archive)
    return fit_masked(trials, reference, plan, count, commands, active, logs, checks, archive, seed)


@contextmanager
def configured(*, fast_archive):
    fit = partial(fit_local, fast_archive=True) if fast_archive else fit_local
    with (patch.object(evidence, 'short_fit', fit),
          patch.multiple(motion, MODELS={**motion.MODELS, **ADDITIONAL}, MOTION={*motion.MOTION, *ADDITIONAL},
                         restore=restore_motion)):
        yield


def run(*args, fast_archive=False, **kwargs):
    with configured(fast_archive=fast_archive):
        return replies.run(*args, **kwargs)

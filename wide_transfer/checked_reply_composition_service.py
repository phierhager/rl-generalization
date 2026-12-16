"""Choose overlapping or serial reply control using protected composition checks."""

from contextlib import nullcontext
from dataclasses import astuple
from functools import partial
from unittest.mock import patch

from wide_transfer import checked_overlap_development as labeled
from wide_transfer import cyclic_motion as periods
from wide_transfer import observed_dynamics_service as learned
from wide_transfer import rapid_reply_rebinding as rapid
from wide_transfer import reply_composition as composition
from wide_transfer import transported_reply_service as transported


SERIAL_LABELED = 'compiled_serial_labeled_replies'
BASE_LABELED_RESTORE = learned.named.restore
BASE_DISCOVERY = learned.Learner.discover
REPLY_TAGS = {*learned.REPLY_TAGS, SERIAL_LABELED}


def restore_labeled(reference, horizon, rules, *, evidence=False):
    tag, _, payload = rules[0][0]
    if tag != SERIAL_LABELED:
        return BASE_LABELED_RESTORE(reference, horizon, rules, evidence=evidence)
    *model, count = payload
    representation = (composition.PartialLabeledSerial if any(None in labels for labels in model[2])
                      else composition.LabeledSerial)
    actor = representation(reference, tuple(model), evidence)
    actor.expected_blocks = count
    return learned.cycle.discovery.base.DeadlineController(actor)


def restore(reference, horizon, rules, *, evidence=False):
    with (patch.object(learned.named, 'restore', restore_labeled),
          patch.object(learned.anonymous, 'Controller', composition.AnonymousSerial)):
        return learned.restore(reference, horizon, rules, evidence=evidence)


def challenge(trials, reference, plan, drives, reports, lags, seed):
    if not trials.clean or trials.available() < composition.PAIR_CHECKS:
        return None
    survey = composition.AdjacentRequests(reference, plan, drives, f'{seed}:adjacent')
    logs = learned.cycle.interventions.histories(trials, survey, composition.PAIR_CHECKS, 'protected_adjacent_requests')
    if len(logs) != composition.PAIR_CHECKS:
        return None
    counts = tuple(composition.contradictions(logs[fold::2], plan, drives, reports, lags) for fold in (0, 1))
    return all(counts)


def rebind(trials, reference, archive, plan, count, drives, tag, program):
    if not archive:
        return ()
    return transported.recheck(trials, reference, archive, plan, count, drives, tag, program)


def previous_serial(archive):
    tag, _, payload = archive[0][0]
    return payload[0][2] if tag == learned.anonymous.TAG else tag == SERIAL_LABELED


def choose_reply(trials, reference, plan, count, drives, reports, lags, seed, archive, tag, program, reuse_composition):
    if reuse_composition and archive:
        serial = previous_serial(archive)
        retained = rebind(trials, reference, archive, plan, count, drives, tag, partial(program, serial))
        if retained:
            return retained, True, serial
    serial = challenge(trials, reference, plan, drives, reports, lags, seed)
    if serial is None:
        return (), False, None
    if not reuse_composition or not archive or serial != previous_serial(archive):
        retained = rebind(trials, reference, archive, plan, count, drives, tag, partial(program, serial))
        if retained:
            return retained, True, serial
    return (), False, serial


def anonymous_candidate(trials, reference, plan, count, active, drives, archive, seed, reuse_composition):
    scout = labeled.Pulses(reference, active, plan, f'{seed}:anonymous-pulses')
    fitted = learned.anonymous_survey(trials, scout, plan, drives, bool(archive))
    if fitted is None:
        return (), False
    replies, lags = fitted
    def program(serial, bindings):
        specification = astuple(plan), drives, replies, bindings
        return (((learned.anonymous.TAG, 'cue', ((specification, lags, serial), count)), ()),)

    rules, reused, serial = choose_reply(trials, reference, plan, count, drives, replies, lags, seed, archive,
                                         learned.anonymous.TAG, program, reuse_composition)
    if rules:
        return rules, reused
    if serial is not None and trials.clean and trials.available() >= labeled.TRAIN + labeled.CHECK:
        fitted, _ = learned.anonymous.fit_goals(trials, reference, plan, count, drives, replies, lags, serial, seed)
        if fitted:
            return program(serial, fitted[0][0][2][0][3]), False
    return (), False


def isolated_labeled(trials, probe, plan, drives, short):
    label = 'protected_labeled_reply_survey'
    previous = learned.cycle.interventions.histories
    original = ()
    if short:
        left, right = (previous(trials, probe, 8, label) for _ in range(2))
        first, second = (labeled.infer_responses(logs, plan, drives, required=8) for logs in (left, right))
        original = left + right
        if first is not None and first == second:
            return first, original
    logs = original + previous(trials, probe, labeled.RESPONSE - len(original), label)
    return labeled.infer_responses(logs, plan, drives), logs


def labeled_candidate(trials, reference, plan, count, active, drives, archive, seed, reuse_composition):
    probe = labeled.Pulses(reference, active, plan, f'{seed}:isolated-labeled')
    replies, logs = isolated_labeled(trials, probe, plan, drives, bool(reuse_composition and archive))
    if replies is None:
        return (), False
    reports = {word for reply in replies for word in reply}
    if composition.contradictions(logs, plan, drives, reports, (1, 2)):
        return (), False

    def program(serial, bindings):
        tag = SERIAL_LABELED if serial else labeled.TAG
        return (((tag, 'cue', (astuple(plan), drives, replies, bindings, count)), ()),)

    rules, reused, serial = choose_reply(trials, reference, plan, count, drives, reports, (1, 2), seed, archive,
                                         labeled.TAG, program, reuse_composition)
    if rules:
        return rules, reused
    if serial is not None and trials.clean and trials.available() >= labeled.TRAIN + labeled.CHECK:
        context = patch.object(labeled, 'Controller', composition.LabeledSerial) if serial else nullcontext()
        with context:
            fitted, _ = labeled.learn_goals(trials, reference, plan, count, drives, replies, seed)
        if fitted:
            return program(serial, fitted[0][0][2][3]), False
    return (), False


def candidate(trials, reference, commands, idle, seed, source, archive, *, reuse_anonymous, reuse_composition):
    detected = labeled.layout(source, commands)
    if detected is None or not trials.clean or trials.available() < labeled.RESPONSE:
        return (), False
    plan, count = detected
    active = tuple(action for action in commands if action != plan.latch)
    drives = tuple(action for action in active if action != idle)
    if len(drives) != 2:
        return (), False
    markers = {*plan.cues, plan.settled}
    alphabet = {word for words, _ in source for word in words if word not in markers}
    if len(alphabet) == 3:
        return anonymous_candidate(trials, reference, plan, count, active, drives, archive if reuse_anonymous else None,
                                   seed, reuse_composition)
    if len(alphabet) == 5:
        return labeled_candidate(trials, reference, plan, count, active, drives, archive, seed, reuse_composition)
    return (), False


def rapid_candidate(trials, reference, commands, archive, seed, *, selective):
    tag, _, payload = archive[0][0]
    if tag == learned.anonymous.TAG:
        ((base, _, _), count) = payload
        layout, drives, _, _ = base
    else:
        layout, drives, _, _, count = payload
    previous = periods.Calendar(*layout)
    if previous.latch not in commands or not set(drives) <= set(commands):
        return ()
    serial = previous_serial(archive)
    inferred = rapid.fit(trials, reference, previous, count, drives, seed, partial=selective and serial)
    if inferred is None:
        return ()
    plan, replies, lags = inferred
    if isinstance(replies[0], tuple):
        candidate_tag = labeled.TAG

        def program(bindings):
            specification = astuple(plan), drives, replies, bindings, count
            return (((SERIAL_LABELED if serial else labeled.TAG, 'cue', specification), ()),)
    else:
        candidate_tag = learned.anonymous.TAG

        def program(bindings):
            specification = astuple(plan), drives, replies, bindings
            return (((learned.anonymous.TAG, 'cue', ((specification, lags, serial), count)), ()),)
    return rebind(trials, reference, archive, plan, count, drives, candidate_tag, program)


def discover_rapid(self, trials, reference, commands, idle, seed, archive, *, selective=False):
    if archive and archive[0][0][0] in REPLY_TAGS:
        reused = rapid_candidate(trials, reference, commands, archive, seed, selective=selective)
        if reused:
            return reused, dict(graph=False, graph_archive='rebound', graph_tested=1,
                                structured_candidate=reused[0][0][0])
    return BASE_DISCOVERY(self, trials, reference, commands, idle, seed, archive)


def run(*args, reuse_composition=False, rapid_archive=False, selective=False, **kwargs):
    discover = partial(candidate, reuse_composition=reuse_composition)
    def quick(self, *arguments):
        return discover_rapid(self, *arguments, selective=selective)

    acquisition = patch.object(learned.Learner, 'discover', quick) if rapid_archive else nullcontext()
    with (patch.multiple(learned, reply_candidate=discover, REPLY_TAGS=REPLY_TAGS),
          patch.object(learned.named, 'restore', restore_labeled),
          patch.object(learned.anonymous, 'Controller', composition.AnonymousSerial), acquisition):
        return learned.run(*args, **kwargs)

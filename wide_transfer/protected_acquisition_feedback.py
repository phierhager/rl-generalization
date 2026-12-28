"""Keep verified reading-producing decisions in place during feedback fitting."""

from collections import defaultdict
from functools import partial
from unittest.mock import patch

from wide_transfer import acquired_event_feedback as acquisition
from wide_transfer import persistent_event_feedback as events
from wide_transfer.recurrent_option_learning import ANY


def focused_effects(probes, support, commands):
    if len(probes) < events.MIN_FIT_RESETS or not support:
        return {}, None
    by_reading = defaultdict(list)
    keys = tuple(support)
    for key, effects in zip(keys, events.model(probes, keys, commands), strict=True):
        by_reading[key[0]].append((key, support[key], effects))
    candidates = []
    for reading, rows in by_reading.items():
        if len(rows) < 2:
            continue
        tailored = sum(weight*max(effects) for _, weight, effects in rows)
        pooled = max(sum(weight*effects[i] for _, weight, effects in rows) for i in range(len(commands)))
        if tailored > pooled:
            candidates.append((tailored-pooled, reading))
    if not candidates:
        return {}, None
    reading = min(candidates, key=lambda item: (-item[0], item[1]))[1]
    result = {}
    for key, _, effects in by_reading[reading]:
        index = max(range(len(commands)), key=lambda i: effects[i])
        if commands[index] is not None:
            result[key] = commands[index]
    return result, reading


def _build(world, reference, capability, deadline, seed, floor, score, *, protect, focus):
    original_groups, original_fit = acquisition.novel_groups, events.sample_assignments
    original_feedback, original_keys = events.PersistentFeedback, events.reached_keys
    original_reset, original_projection = events.authenticated_reset, events.project_effects
    groups_confirmed = False
    evidence = dict(protected_readings=(), acquisition_fit_resets=0, acquisition_fit_label_reads=0, focused_reading=None)

    def groups(passive, histories, minimum):
        nonlocal groups_confirmed
        detected = original_groups(passive, histories, minimum)
        if minimum == acquisition.MIN_NOVEL_VISITS:
            groups_confirmed = bool(detected)
        return detected

    def fit(environment, reader, continuation, contract, memory, commands, retreat, measure, fit_end, fit_seed, **settings):
        if not groups_confirmed:
            return original_fit(environment, reader, continuation, contract, memory, commands, retreat, measure,
                                fit_end, fit_seed, **settings)
        rules = getattr(continuation.representation, 'rules', ())
        protected = frozenset(feature[1] for feature, _ in rules if feature != ANY and feature[0] == 0) if protect else frozenset()
        tokens = frozenset(token for group in memory.groups for token in group)
        evidence['protected_readings'] = tuple(sorted(protected))

        class PreserveAcquisition(original_feedback):
            def action(self, context, remaining, abort=False):
                if not abort and context[1] in protected:
                    return self.reference.action(context[0], remaining)
                return super().action(context, remaining, abort)

        def changed_keys(event_memory, readings):
            return (key for key in original_keys(event_memory, readings) if key[0] not in protected)

        def measured_reset(*args, **kwargs):
            trial, raw, charge, verified = original_reset(*args, **kwargs)
            if verified:
                evidence['acquisition_fit_resets'] += 1
                evidence['acquisition_fit_label_reads'] += sum(reading in tokens for reading in events.readings(trial))
            return trial, raw, charge, verified

        with patch.multiple(events, PersistentFeedback=PreserveAcquisition, reached_keys=changed_keys,
                            authenticated_reset=measured_reset):
            return original_fit(environment, reader, continuation, contract, memory, commands, retreat, measure,
                                fit_end, fit_seed, **settings)

    def projection(probes, support, commands):
        if not focus or not groups_confirmed:
            return original_projection(probes, support, commands)
        choices, reading = focused_effects(probes, support, commands)
        evidence['focused_reading'] = reading
        return choices, {}

    with (patch.object(acquisition, 'novel_groups', groups),
          patch.multiple(events, sample_assignments=fit, project_effects=projection)):
        options, status, receipt = acquisition.retained(world, reference, capability, deadline, seed, floor, score)
    return options, status, dict(receipt, **evidence)


comparison = partial(_build, protect=False, focus=False)
protected = partial(_build, protect=True, focus=False)
focused = partial(_build, protect=True, focus=True)

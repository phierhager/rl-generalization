"""Recheck an archived goal after reply-source labels change their availability."""

from itertools import permutations, product
from statistics import mean
from unittest.mock import patch

from wide_transfer import observed_dynamics_service as learned


ACQUIRE = learned.reply_candidate
NAMED, ANONYMOUS = learned.named.overlap.TAG, learned.anonymous.TAG


def previous_goal(archive):
    tag, _, payload = archive[0][0]
    if tag == ANONYMOUS:
        ((base, _, _), count) = payload
        layout, drives, _, binding = base
    else:
        layout, drives, _, binding, count = payload
    return tag, layout[0], drives, binding, count


def transported_bindings(archive, plan, count, drives, new_tag):
    _, cues, earlier_drives, old, earlier_count = previous_goal(archive)
    if count != earlier_count or len(plan.cues) != len(cues) or set(drives) != set(earlier_drives):
        return
    if set(cues) == set(plan.cues):
        correspondences = (tuple(cue for cue, _ in old),)
    else:
        correspondences = permutations(plan.cues)
    sign_options = 2 if new_tag == ANONYMOUS else 4
    offered = set()
    for mapped, role_swap, positive in product(correspondences, (0, 1), range(sign_options)):
        binding = []
        for word, (_, (variant, choice)) in zip(mapped, old, strict=True):
            if variant is None:
                binding.append((word, (variant, choice)))
                continue
            target = drives.index(earlier_drives[(choice - 1) & 1]) ^ role_swap
            binding.append((word, (variant, 1 + (positive << 1) + target)))
        candidate = tuple(sorted(binding))
        if candidate not in offered:
            offered.add(candidate)
            yield candidate


def recheck(trials, reference, archived, plan, count, drives, tag, program):
    target = trials.floor + .80 * (1. - trials.floor)
    for binding in transported_bindings(archived, plan, count, drives, tag):
        if trials.available() < 6 or not trials.clean:
            return ()
        rules = program(binding)
        actor = learned.restore(reference, trials.span - 1, rules, evidence=True)
        first = trials.sample(actor, 'cross_readout_goal_first')
        if first is not None and first[1] >= target:
            fresh = trials.gather(actor, 5, 'cross_readout_goal_check')
            if len(fresh) == 5 and mean((first[1], *(value for _, value in fresh))) >= target:
                return rules
    return ()


def candidate(trials, reference, commands, idle, seed, source, archived, *, reuse_anonymous):
    def inherited():
        return ACQUIRE(trials, reference, commands, idle, seed, source, archived, reuse_anonymous=reuse_anonymous)

    if not archived or archived[0][0][0] not in (NAMED, ANONYMOUS):
        return inherited()
    overlap = learned.named.overlap
    detected = overlap.layout(source, commands)
    if detected is None or not trials.clean or trials.available() < overlap.RESPONSE:
        return inherited()
    plan, count = detected
    active = tuple(action for action in commands if action != plan.latch)
    drives = tuple(action for action in active if action != idle)
    other = {*plan.cues, plan.settled}
    interior = {word for words, _ in source for word in words if word not in other}
    old_tag = archived[0][0][0]
    if len(drives) != 2 or (old_tag == NAMED and len(interior) != 3) or (old_tag == ANONYMOUS and len(interior) != 5):
        return inherited()
    if old_tag == NAMED:
        survey = overlap.Pulses(reference, active, plan, f'{seed}:anonymous-pulses')
        fitted = learned.anonymous_survey(trials, survey, plan, drives, True)
        if fitted is None:
            return (), False
        replies, lags = fitted

        def program(binding):
            return learned.anonymous_program(plan, count, drives, replies, lags, binding)

        retained = recheck(trials, reference, archived, plan, count, drives, ANONYMOUS, program)
        if retained:
            return retained, True
        if trials.clean and trials.available() >= overlap.TRAIN + overlap.CHECK:
            rules, _ = learned.anonymous.fit_goals(trials, reference, plan, count, drives, replies, lags, False, seed)
            if rules:
                return program(rules[0][0][2][0][3]), False
    else:
        replies = learned.reply_budget.short(trials, reference, plan, active, drives, seed, archived)
        if replies is None:
            return (), False

        def program(binding):
            return learned.named.program(plan, drives, replies, binding, count)

        retained = recheck(trials, reference, archived, plan, count, drives, NAMED, program)
        if retained:
            return retained, True
        if trials.clean and trials.available() >= overlap.TRAIN + overlap.CHECK:
            rules, _ = overlap.learn_goals(trials, reference, plan, count, drives, replies, seed)
            if rules:
                return program(rules[0][0][2][3]), False
    return (), False


restore = learned.restore


def run(*args, **kwargs):
    with patch.object(learned, 'reply_candidate', candidate):
        return learned.run(*args, **kwargs)

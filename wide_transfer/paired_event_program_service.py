"""Nominate event-indexed complete programs when fixed timing is unresolved."""

from statistics import mean

from wide_transfer import paired_event_program_development as development
from wide_transfer.public_commitment_slot_development import infer_opportunities
from wide_transfer import public_commitment_slot_service as slot
from wide_transfer.envelope_learner import DeadlineController


TAG = 'checked_paired_event_program'


def restore(reference, rules):
    _, _, (count, choices) = rules[0][0]
    return DeadlineController(development.Events(reference, count, None, dict(choices)))


def nominate(trials, reference, capability, seed, passive, stats):
    if passive is None or not trials.clean:
        return ()
    words, actions = passive
    if infer_opportunities(words, required=slot.PASSIVE):
        return ()
    count = development.event_count(words)
    commands = tuple(sorted(set(capability.allowed_commands) - set(actions.ravel()) - {reference.fallback}))
    if not count or len(commands) != 3:
        return ()
    stats['paired_timing'] += 1
    resets = slot.FIT[slot.FULL]
    if trials.available() < resets + slot.SCREEN + slot.RESERVE:
        return ()

    def actor(ref, tape):
        return development.Events(ref, count, tape)

    choices, covered = development.fit_programs(trials, reference, actor, count, commands, seed)
    stats['paired_assignments'] += covered
    if not choices or covered != resets:
        return ()
    rules = (((TAG, True, (count, tuple(sorted(choices.items())))), ()),)
    candidate = restore(reference, rules)
    checked = trials.gather(candidate, slot.SCREEN, 'independent_paired_event_return')
    if len(checked) == slot.SCREEN and mean(value for _,value in checked) - trials.floor >= slot.MIN_GAIN*(1-trials.floor):
        stats['paired_nominations'] += 1
        return rules
    return ()


def reconsider(next_route, trials, reference, capability, seed, archive, *, captured, stats, **options):
    owned = bool(archive and archive[0][0][0][0] == TAG)
    if archive and not owned:
        return next_route(trials, reference, capability, seed, archive, **options)

    start = trials.world.spent
    try:
        if owned:
            rules, gain = archive
            if trials.available() >= slot.ARCHIVE+slot.RESERVE:
                validated = trials.gather(restore(reference,rules), slot.ARCHIVE, 'paired_event_archive_check')
                if len(validated) == slot.ARCHIVE and mean(raw for _,raw in validated)-trials.floor >= slot.RETAINED*gain:
                    stats['paired_rechecks'] += 1
                    return rules, 'policy_rechecked'
            if not trials.clean:
                return (), 'unverified_paired_event_archive'
        passive = captured.get(trials, {}).get('baseline')
        if passive is None and owned and trials.available() >= slot.PASSIVE+slot.FIT[slot.FULL]+slot.SCREEN+slot.RESERVE:
            passive = slot.baseline.pure.probe.gather(trials, reference, slot.PASSIVE, 'paired_event_archive_preview')
        candidate = nominate(trials, reference, capability, seed, passive, stats)
        if candidate or not trials.clean:
            return candidate, 'paired_event_candidate' if candidate else 'unverified_paired_event'
    finally:
        stats['paired_event_charge'] += trials.world.spent-start
    return next_route(trials, reference, capability, seed, None, **options)

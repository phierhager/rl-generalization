"""Try verified state-graph transport of an archived clock-conditioned policy."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice, permutations, product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_transfer_runner as service
from wide_transfer import contextual_delay_transfer_external as recent
from wide_transfer import protected_excitation_external as older
from wide_transfer.context_exogeneity_development import group_labels


clock, learner = service.clock, service.BASE_LEARNER
live, model, feedback = learner.live, learner.model, learner.feedback
REFERENCE, TRANSPORT = ARMS = 'fresh_clock_fit', 'checked_clock_archive_transport'
SOURCE, SELECT, VERIFY, REPEATS, MAX_MAPS = 16, 6, 6, 2, 8
NAMESPACE = 'disclosed-clock-archive-transport'
FAMILIES = {recent.tasks.JET: recent, recent.tasks.SYNDROME: recent, older.tasks.LATCH: older}
BASE_RECONSIDER = learner.reconsider


def components(graph, commands):
    members = defaultdict(list)
    labels = group_labels(graph, commands)
    for word, component in sorted(labels.items()):
        members[component].append(word)
    return tuple(tuple(words) for _, words in sorted(members.items()))


def component_maps(old, new, prior, current, commands):
    if len(prior) != len(current) or len(current) > 6:
        return
    for arrangement in permutations(current):
        image = dict(zip(prior, arrangement, strict=True))
        if all((before, action) in old and (image[before], action) in new and
               image.get(old[before, action]) == new[image[before], action]
               for before, action in product(prior, commands)):
            yield tuple((present, before) for before, present in image.items())


def alignments(old, current, commands):
    first, second = components(old, commands), components(current, commands)
    if not first or len(first) != len(second) or sorted(map(len, first)) != sorted(map(len, second)):
        return ()
    choices = [tuple((number, mapping) for number, prior in enumerate(first)
                     for mapping in component_maps(old, current, prior, group, commands)) for group in second]
    if not all(choices):
        return ()
    choices.sort(key=len)
    visited = 0

    def search(index, used, joined):
        nonlocal visited
        visited += 1
        if visited > 512:
            return
        if index == len(choices):
            yield dict(joined)
            return
        for number, mapping in choices[index]:
            if number not in used:
                yield from search(index + 1, used | {number}, (*joined, *mapping))

    maps = tuple(islice(search(0, frozenset(), ()), MAX_MAPS + 1))
    if visited > 512 or len(maps) > MAX_MAPS:
        return ()
    return maps


def rules_for(archive, delays, transitions, commands):
    _, _, old_edges, old_word_indices, old_commands, old_plan = archive[0][0][2]
    if tuple(commands) != tuple(old_commands):
        return ()
    old_indices = dict(old_word_indices)
    words = tuple(sorted({word for word, _ in transitions}))
    mappings = alignments(dict(old_edges), transitions, commands)
    table = {tuple(tuple(row[old_indices[match[word]]] for word in words) for row in old_plan)
             for match in mappings if set(match) == set(words)}
    metadata = (clock.FORMAT, tuple(sorted(delays.items())), tuple(sorted(transitions.items())),
                tuple((word, i) for i, word in enumerate(words)), commands)
    return tuple((((learner.TAG, True, (*metadata, body)), ()),) for body in sorted(table))


def check_programs(trials, reference, seed, programs, archived_gain, counts):
    counts['compatible_transports'] += len(programs)
    votes = [[] for _ in programs]
    schedule = list(range(len(programs))) * REPEATS if len(programs) > 1 else []
    Random(f'{seed}:archive-program-crossover').shuffle(schedule)
    for index in schedule:
        actor = clock.restore(reference, trials.span - 1, programs[index], evidence=True)
        sample = trials.sample(actor, 'protected_clock_archive_assignment')
        if sample is None:
            return ()
        votes[index].append(sample[1])
    winner = max(range(len(programs)), key=lambda index: mean(votes[index]) if votes[index] else 0.)
    actor = clock.restore(reference, trials.span - 1, programs[winner], evidence=True)
    screen = trials.gather(actor, live.SCREEN, 'independent_clock_archive_return')
    retain = max(archived_gain * live.slot.RETAINED, live.slot.MIN_GAIN * (1. - trials.floor))
    if len(screen) == live.SCREEN and mean(raw for _, raw in screen) - trials.floor >= retain:
        counts['transport_nominations'] += 1
        return programs[winner]
    return ()


def transport(trials, reference, capability, seed, archive, counts):
    reserved = (MAX_MAPS * REPEATS + live.SCREEN + live.slot.RESERVE) * trials.span
    probes = (SOURCE + SELECT + VERIFY) * min(trials.span, learner.PULSE_STEPS + 2)
    if not trials.clean or trials.deadline - trials.world.spent < reserved + probes:
        return ()
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    if not commands:
        return ()
    start = trials.world.spent
    counts['transport_attempts'] += 1
    try:
        scout = live.DeadlineController(learner.Pulse(commands, reference.fallback, f'{seed}:archive-alignment'))
        pulses = trials.gather(scout, SOURCE + SELECT + VERIFY, 'protected_clock_archive_alignment')
        if len(pulses) != SOURCE + SELECT + VERIFY:
            return ()
        paths = clock.record_delay_samples(pulses)
        _, global_model, local_model = model.select(paths[:SOURCE], paths[SOURCE:SOURCE + SELECT],
                                                    paths[SOURCE + SELECT:])
        delays, rows, _, valid = local_model if local_model[-1] else global_model
        if not valid:
            return ()
        transitions = {key: feedback.modal(value) for key, value in rows.items()}
        programs = rules_for(archive[0], delays, transitions, commands)
        if not programs:
            return ()
        return check_programs(trials, reference, seed, programs, archive[1], counts)
    finally:
        counts['transport_charge'] += trials.world.spent - start


def reconsider(trials, reference, capability, seed, archive, *, archive_telemetry, **options):
    if archive and archive[0][0][0][0] == learner.TAG and archive[0][0][0][2][0] == clock.FORMAT:
        found = transport(trials, reference, capability, seed, archive, archive_telemetry)
        if found or not trials.clean:
            return found, 'clock_archive_reassigned' if found else 'clock_archive_declined'
    return BASE_RECONSIDER(trials, reference, capability, seed, archive, **options)


def evaluate(identity):
    family, law, draw = identity
    design = FAMILIES[family]
    shared = None
    rows = []
    for arm in ARMS:
        counts = dict(transport_attempts=0, compatible_transports=0, transport_nominations=0, transport_charge=0)
        selected = partial(reconsider, archive_telemetry=counts) if arm == TRANSPORT else BASE_RECONSIDER
        with patch.object(learner, 'reconsider', selected):
            result, _ = service.run(design, identity, NAMESPACE, service.PRIMARY)
        arm_record, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('archive transport must face identical clocks and environment draws')
        shared = result
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, **counts,
                         **{phase: arm_record['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                         cumulative=arm_record['cumulative_gain'], active=arm_record['scores']['final']['active'],
                         raw=arm_record['any_raw_loss'], paid=arm_record['paid_loss'], scope=arm_record['scope_failure']))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', default=2272500, type=int)
    cli.add_argument('--draws', default=16, type=int)
    cli.add_argument('--workers', default=4, type=int)
    cli.add_argument('--output', required=True, type=Path)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in FAMILIES[family].regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])

"""Discover identical decision-event sequences at different public times."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import commitment_slot_transfer_external as disclosed
from wide_transfer import public_commitment_slot_development as slot
from wide_transfer.envelope_learner import DeadlineController


ARMS = 'fixed_decision_times', 'ordered_paired_events'
PASSIVE, FIT, ASSESS = 12, 48, 32


def event_count(paths):
    counts = set()
    for path in paths:
        paired = slot.pulse_slots(path)
        changes = sum(before != after for before, after in zip(path, path[1:]))
        if changes != 2 * len(paired):
            return 0
        counts.add(len(paired))
    count, = counts if len(counts) == 1 else (0,)
    return count if 3 <= count <= 8 else 0


class Events:
    guards, table = {}, {}

    def __init__(self, reference, count, default, contexts=None):
        self.reference, self.representation, self.fallback = reference, self, reference.fallback
        self.count, self.default, self.contexts = count, default, contexts or {}

    def start(self, observation):
        word = slot.Schedule.word(observation)
        return self.reference.representation.start(observation), word, 0, 0, self.contexts.get(word, self.default), True

    def advance(self, state, action, observation):
        reference, word, run, ordinal, choices, clean = state
        current = slot.Schedule.word(observation)
        changed = current != word
        ordinal += not run and changed
        clean = clean and (run != 2 if changed else run != 1) and ordinal <= self.count
        return (self.reference.representation.advance(reference, action, observation), current,
                run + 1 if changed else 0, ordinal, choices, clean)

    def action(self, state, remaining, abort=False):
        reference, _, run, ordinal, choices, clean = state
        if not abort and clean and choices is not None and run == 1:
            return choices[ordinal - 1]
        return self.reference.action(reference, remaining, abort)


def prepare(trials, world, reference):
    data = trials.gather(DeadlineController(reference), PASSIVE, 'paired_event_reference')
    paths = [slot.evidence.words_and_commands(record)[0] for record, _ in data]
    if len(paths) != PASSIVE or len({len(path) for path in paths}) != 1:
        return (), 0, ()
    timing = slot.infer_opportunities(paths, required=PASSIVE)
    count = event_count(paths)
    neutral = {action for trial, _ in data for _, action, _ in trial.trace}
    commands = tuple(sorted(set(world.pressure_capability().allowed_commands) - neutral - {reference.fallback}))
    return timing, count, commands


def fit_programs(trials, reference, actor, slots, commands, seed):
    rng = Random(f'{seed}:matched-complete-programs')
    received = []
    for _ in range(FIT):
        tape = tuple(rng.choice(commands) for _ in range(slots))
        outcome = trials.sample(DeadlineController(actor(reference, tape)), 'paired_event_randomized_program')
        if outcome is None:
            return {}, len(received)
        recorded, gain = outcome
        path = tuple(action for _, action, _ in recorded.trace if action in commands)
        if path == tape:
            received.append((recorded.observation[0], path, gain - trials.floor))
    return (slot.fit(received, commands, slot.REPLAY) if received else {}), len(received)


def compare(identity):
    family, law, draw = identity
    seed = f'disclosed-paired-event-program:{draw}'
    results = []
    for arm in ARMS:
        world = disclosed.Episodes(family, law, 0, f'{seed}:fit')
        try:
            reference = disclosed.reference(world)
            with patch.object(world, 'discovery_scope', True):
                current = slot.trials(world, PASSIVE + FIT)
                timing, count, commands = prepare(current, world, reference)
                if arm == ARMS[0]:
                    count = len(timing)
                    constructor = lambda ref, default, contexts=None: slot.Schedule(ref, timing, default, contexts)
                else:
                    constructor = lambda ref, default, contexts=None: Events(ref, count, default, contexts)
                programs, complete = {}, 0
                if count and len(commands) == 3:
                    programs, complete = fit_programs(current, reference, constructor, count, commands, seed)
            charge = world.spent
            paid_failure = not current.clean
        finally:
            world.close()
        test = disclosed.Episodes(family, law, 0, f'{seed}:evaluation')
        try:
            with patch.object(test, 'discovery_scope', True):
                assessment = slot.trials(test, ASSESS)
                actor = constructor(disclosed.reference(test), None, programs)
                returns = assessment.gather(DeadlineController(actor), ASSESS, 'paired_event_program_assessment')
            width = disclosed.ceiling(family, law) - test.baseline
            gain = mean((value - test.baseline) / width for _, value in returns) if len(returns) == ASSESS else 0.
        finally:
            test.close()
        results.append(dict(family=family, law=law, draw=draw, arm=arm, gain=gain, supported=bool(count), events=count,
                            fitted_contexts=len(programs), complete=complete, charge=charge,
                            scope_failed=paid_failure or not assessment.clean))
    return results


def summarize(rows):
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[row['family'], row['law'], row['arm']].append(row)
    for (family, law, arm), records in sorted(by_cell.items()):
        yield dict(family=family, law=law, arm=arm, draws=len(records),
                   **{key: mean(r[key] for r in records) for key in (
                       'gain', 'supported', 'events', 'fitted_contexts', 'complete', 'charge', 'scope_failed')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--families', nargs='+', default=tuple(disclosed.NOMINATIONS))
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--summary', type=Path, required=True)
    args = cli.parse_args()
    laws = 'stationary', 'dynamics', 'objective', 'observation', 'actions'
    cases = product(args.families, laws, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = [row for group in pool.map(compare, cases) for row in group]
    write_csv(args.output, results)
    write_csv(args.summary, list(summarize(results)))

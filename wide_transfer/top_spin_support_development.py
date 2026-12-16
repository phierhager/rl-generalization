"""Measure decision support from the traces preceding each TopSpin lease."""

import argparse
from collections import Counter
from functools import partial
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer.archive_companion import PANEL, lock
from wide_transfer.archive_companion_panel import FAMILY, TopSpinEpisodes, regimes
from wide_transfer.archived_fit import ArchivedFit
from wide_transfer.continual_evaluation import CHANGE_WINDOW, RECOVERY, TOTAL
from wide_transfer.stochastic_decisions import run


DRAWS = range(978000, 978016)
SHARDS = 4


class RecordedEpisodes(TopSpinEpisodes):
    def __init__(self, regime, edit, seed):
        super().__init__(FAMILY, regime, edit, seed)
        self.trace = []

    def reset(self):
        observation = super().reset()
        self.public = observation
        return observation

    def step(self, action):
        clock, public, hidden = self.spent, int(self.public), self.task.board
        issued, result = super().step(action)
        self.trace.append((clock, public, hidden, issued))
        self.public = result.observation
        return issued, result


def count_support(trace, tickets, stop, empty, edit):
    accumulated, current, sampled = set(), set(), Counter()
    at_lease = set()
    cursor = 0
    recorded_lease = None
    last_era = None
    for clock, observed, board, action in trace:
        if clock >= stop:
            break
        era = "prior" if clock < edit else "later"
        if era != last_era:
            current.clear()
            last_era = era
        while cursor < len(tickets) and tickets[cursor]['end'] <= clock:
            cursor += 1

        public_pair, native_pair = ('public', observed, action), ('native', board, action)
        intent = ('action', action)
        deployed = cursor < len(tickets) and tickets[cursor]['start'] <= clock < tickets[cursor]['end']
        if deployed and recorded_lease != cursor:
            at_lease = accumulated.copy()
            recorded_lease = cursor
        if deployed and action != empty:
            sampled[era, 'actions'] += 1
            sampled[era, 'public_pair_new_at_lease'] += public_pair not in at_lease
            sampled[era, 'native_pair_new_at_lease'] += native_pair not in at_lease
            sampled[era, 'action_new_at_lease'] += intent not in at_lease
            sampled[era, 'public_pair_first_in_regime'] += public_pair not in current
            sampled[era, 'native_pair_first_in_regime'] += native_pair not in current

        evidence = (public_pair, native_pair, intent)
        accumulated.update(evidence)
        current.update(evidence)
    return sampled


FIELDS = ('actions', 'public_pair_new_at_lease', 'native_pair_new_at_lease', 'action_new_at_lease',
          'public_pair_first_in_regime', 'native_pair_first_in_regime')


def case(mode, draw):
    seed = f"{PANEL.namespace}:support:{FAMILY}:{draw}"
    clock = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    world = RecordedEpisodes(mode, clock, f"training:{seed}")
    try:
        factory = partial(ArchivedFit, previous={}, archives={})
        learned = run(world, f"learner:{seed}", TOTAL, fit_factory=factory)
        if learned['spent'] != TOTAL or learned['blocked']:
            raise ValueError('a support diagnostic violated the registered interaction or action limits')
        edit = TOTAL if mode == 'stationary' else clock
        support = count_support(world.trace, learned['tickets'], clock + RECOVERY, world.interface.fallback, edit)
    finally:
        world.close()
    phases = ('prior',) if mode == 'stationary' else ('prior', 'later')
    for phase in phases:
        yield dict(family=FAMILY, regime=mode, draw=draw, phase=phase,
                   **{field: support[phase, field] for field in FIELDS})


def study(shard, output):
    lock()
    rows = [row for mode in regimes(FAMILY) for draw in DRAWS[shard::SHARDS] for row in case(mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    summary = []
    for mode, phase in dict.fromkeys((row['regime'], row['phase']) for row in rows):
        selected = [row for row in rows if (row['regime'], row['phase']) == (mode, phase)]
        counts = {field: sum(row[field] for row in selected) for field in FIELDS}
        summary.append(dict(family=FAMILY, regime=mode, phase=phase, draws=len(selected), **counts))
    write_csv(output / 'support.csv', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, choices=range(SHARDS), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    study(args.shard, args.output)

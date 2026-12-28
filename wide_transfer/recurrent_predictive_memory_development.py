"""Test if a predictive validation set recognizes when sparse event memory transfers."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import log
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.recurrent_event_memory_development import ARMS, DevelopmentPanel, reference_histories
from wide_transfer.recurrent_event_memory_development import discover_events, design
from wide_transfer.recurrent_option_development import case as assess
from wide_transfer.recurrent_option_learning import DEPTH


DRAWS = range(1842680, 1842692)
MIN_LOG_GAIN = .02
CONTEXT_STRENGTH = 4.


def transitions(trajectories, events):
    for path in trajectories:
        rows, remembered, elapsed = [], 0, 0
        for reading, outcome in zip(path, path[1:]):
            if reading in events:
                remembered, elapsed = events[reading], 0
            else:
                elapsed += 1
            recent = remembered if elapsed <= DEPTH else 0
            rows.append((reading, outcome, recent, remembered))
        yield rows


def predictive_margin(training, validation, events):
    base, recent, persistent = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    vocabulary = {reading for path in training for reading in path}
    for path in transitions(training, events):
        for reading, outcome, short, long in path:
            base[reading][outcome] += 1
            recent[reading, short][outcome] += 1
            persistent[reading, long][outcome] += 1
    evidence = [[], []]
    for path in transitions(validation, events):
        for reading, outcome, short, long in path:
            count = base[reading]
            probability = (count[outcome] + 1./(len(vocabulary)+1)) / (count.total() + 1.)
            for scored, context in zip(evidence, (recent[reading, short], persistent[reading, long]), strict=True):
                contextual = (context[outcome] + CONTEXT_STRENGTH*probability) / (context.total() + CONTEXT_STRENGTH)
                scored.append(log(contextual/probability))
    return tuple(mean(values) if values else 0. for values in evidence)


class PredictivePanel(DevelopmentPanel):
    def __init__(self, arm):
        super().__init__(arm)
        self.score = (0., 0.)

    def discover(self, world, reference):
        events = discover_events(reference_histories(world, reference))
        calibration = reference_histories(world, reference)
        odd, even = calibration[1::2], calibration[::2]
        forward = predictive_margin(odd, even, events)
        reverse = predictive_margin(even, odd, events)
        self.score = tuple(min(first, second) for first, second in zip(forward, reverse, strict=True))
        if self.arm == 'predictive_gate':
            best = max(range(2), key=self.score.__getitem__)
            self.arm = ARMS[best+1] if self.score[best] >= MIN_LOG_GAIN else ARMS[0]
        return events


def case(identity):
    records = []
    for arm in (ARMS[0], ARMS[-1], 'predictive_gate'):
        panel = PredictivePanel(arm)
        result = assess(identity, panel=panel)
        records.append(dict(result, arm=arm, selected=panel.arm, recent_log_gain=panel.score[0],
                            persistent_log_gain=panel.score[1]))
    return records


def report(output, workers):
    tasks = [(family, law, draw) for family, spec in design.FAMILIES.items() if spec.qualified
             for law, draw in product(design.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))

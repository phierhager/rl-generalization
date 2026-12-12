"""Compare support-triggered retreat with exactly matched counts and decision times."""

import argparse
from collections import Counter
from itertools import product
from math import isclose
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.certified_feedback_panel import FeedbackEpisodes
from wide_transfer.certified_feedback_study import lock
from wide_transfer.certified_marker_memory import MarkerMemoryFit, restore
from wide_transfer.continual_evaluation import CHANGE_WINDOW, TOTAL
from wide_transfer.live_success_memory_development import with_memory
from wide_transfer.neighborhood_support_development import (
    ASSESSMENT_RESETS, FAMILIES_TO_TEST, REFERENCES, SHARDS, InitialReadouts, Neighborhoods, measure, paths,
)
from wide_transfer.panel import REGIMES
from wide_transfer.top_spin_support_ablation import checkpoint


DRAWS = range(1050800, 1050808)


def matched_probabilities(lengths, stop_times):
    """Average random assignments without reusing episodes or cutting one after its end."""
    lengths = np.asarray(lengths)
    unchanged = np.ones(len(lengths))
    used = 0
    for age, stops in sorted(Counter(tick for tick in stop_times if tick is not None).items(), reverse=True):
        live = lengths > age
        remaining = int(live.sum()) - used
        if not 0 < stops <= remaining:
            raise ValueError("a targeted stop has no count-matched at-risk assignment")
        unchanged[live] *= (remaining - stops) / remaining
        used += stops
    probabilities = 1 - unchanged
    if not isclose(float(probabilities.sum()), used, abs_tol=1e-9):
        raise ValueError("the expected number of matched stops changed")
    return probabilities


def case(family, mode, draw):
    seed = f"support-risk-set:{family}:{draw}"
    change = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    environment = FeedbackEpisodes(family, mode, change, f"training:{seed}")
    try:
        source = InitialReadouts(environment)
        learned = with_memory(source, f"learner:{seed}", TOTAL, MarkerMemoryFit, restore)
        if learned["spent"] != TOTAL or learned["blocked"]:
            raise ValueError("the frozen support fit exceeded the registered limits")
        key, _ = checkpoint(learned, mode, change)
        floor, fallback = environment.interface.fixed_retreat, environment.interface.fallback
        train = [row for row in source.history if row[0] % 2 == 0]
        validation = [row for row in source.history if row[0] % 2 != 0]
    finally:
        environment.close()
    metric = Neighborhoods(train, seed) if key is not None and train and validation else None
    limits = metric.calibrate(validation) if metric is not None else None
    if key is None:
        values = np.full(ASSESSMENT_RESETS, floor)
        measured = [([None] * len(REFERENCES), [0] * len(REFERENCES), 0) for _ in values]
    else:
        trials = paths(FeedbackEpisodes, family, mode, f"assessment:{seed}", learned["records"][key], True, ASSESSMENT_RESETS)
        values = np.asarray([trial.returned for trial in trials], dtype=float)
        measured = list(measure(trials, fallback, metric, limits))
    lengths = [row[2] for row in measured]
    for index, reference in enumerate(REFERENCES):
        times = [row[0][index] for row in measured]
        probabilities = matched_probabilities(lengths, times)
        stops = np.asarray([tick is not None for tick in times])
        targeted = np.where(stops, floor, values)
        matched = (1 - probabilities) * values + probabilities * floor
        yield dict(family=family, regime=mode, draw=draw, reference=reference, floor=floor,
                   released=key is not None, calibrated=limits is not None, original=float(values.mean()),
                   targeted=float(targeted.mean()), matched=float(matched.mean()),
                   cuts=int(stops.sum()), matched_cuts=float(probabilities.sum()),
                   decisions=sum(lengths), marked=sum(row[1][index] for row in measured))


def study(family, shard, output):
    lock()
    rows = [row for draw, mode in product(DRAWS[shard::SHARDS], REGIMES) for row in case(family, mode, draw)]
    cells = []
    for mode, reference in product(REGIMES, REFERENCES):
        group = [row for row in rows if (row["regime"], row["reference"]) == (mode, reference)]
        cells.append(dict(family=family, regime=mode, reference=reference, draws=len(group),
                          **{field: sum(row[field] for row in group)
                             for field in ("released", "calibrated", "cuts", "matched_cuts", "decisions", "marked")},
                          **{field: mean(row[field] for row in group) for field in ("original", "targeted", "matched")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "support-risk-set.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES_TO_TEST, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)

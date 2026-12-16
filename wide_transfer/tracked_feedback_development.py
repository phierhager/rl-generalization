"""Test whether independently identifiable moving markers support feedback reuse."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.core import select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.feedback_distillation_development import NearestFeedback, RINGS
from wide_transfer.live_response_panel import LiveResponseEpisodes
from wide_transfer.live_response_study import lock
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_panel import StochasticEpisodes
from wide_transfer.structured_decisions import build_bank
from wide_transfer.structured_panel import StructuredEpisodes
from wide_transfer.success_reuse_development import FIT_LIMIT, demonstrations
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.viability_discovery_development import public, score


WORLDS = {"breakout": LiveResponseEpisodes, "freeway": StructuredEpisodes, "maze": StochasticEpisodes, RINGS: ReplanningEpisodes}
REGIMES = ("stationary", "observation")
ARMS = ("legacy", "raw_history", "marker_positions", "marker_motion")
DRAWS = range(1042720, 1042728)
SHARDS = 4
MAX_MARKERS = 8


def singleton(board, label):
    matched = np.flatnonzero(board.ravel() == label)
    if len(matched) != 1:
        return None
    return np.unravel_index(int(matched[0]), board.shape)


def tested_labels(samples):
    folds = [np.asarray([view(t[0]) for t in samples if t[-1] % 2 == side]) for side in (0, 1)]
    if min(map(len, folds)) < 8:
        return ()
    common = np.intersect1d(np.unique(folds[0]), np.unique(folds[1]))
    retained = []
    for label in common:
        matched = [fold.reshape(len(fold), -1) == label for fold in folds]
        visible = [frames.sum(axis=1) == 1 for frames in matched]
        frequency = min(known.mean() for known in visible)
        locations = [np.flatnonzero(frames[known].any(axis=0)) for frames, known in zip(matched, visible, strict=True)]
        if frequency >= .80 and min(map(len, locations)) >= 2:
            retained.append((frequency, min(map(len, locations)), int(label)))
    return tuple(label for _, _, label in sorted(retained, reverse=True)[:MAX_MARKERS])


class MarkerFeedback(NearestFeedback):
    def __init__(self, samples, fallback, labels, motion):
        self.markers, self.motion = labels, motion
        self.shape = tuple(view(samples[0][0]).shape)
        self.scale_position = np.maximum(np.asarray(self.shape) - 1, 1)
        self.pairs = tuple(combinations(range(len(self.markers)), 2))
        super().__init__(samples, fallback, history=True)

    def markers_in(self, observation):
        board = view(observation)
        if board is None or board.shape != self.shape:
            return np.zeros((len(self.markers), 2)), np.zeros(len(self.markers), dtype=bool)
        cells = [singleton(board, marker) for marker in self.markers]
        observed = np.asarray([cell is not None for cell in cells], dtype=bool)
        points = np.asarray([cell if cell is not None else (0, 0) for cell in cells]) / self.scale_position
        return points, observed

    def readouts(self, current, previous):
        rows = []
        for now, before in zip(current, previous, strict=True):
            positions, seen = self.markers_in(now)
            features = [positions.ravel(), seen.astype(float)]
            if self.motion:
                prior, previous_seen = self.markers_in(before)
                tracked = seen & previous_seen
                delta = (positions - prior) * tracked[:, None]
                features.extend((delta.ravel(), tracked.astype(float)))
                if self.pairs:
                    left, right = np.asarray(self.pairs).T
                    relative = (positions[left] - positions[right]) * (seen[left] & seen[right])[:, None]
                    features.append(relative.ravel())
            rows.append(np.concatenate(features))
        return np.asarray(rows)


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"marker-feedback:{family}:{draw}"
    source = public(make, family, regime, f"training:{seed}")
    try:
        world = CheckedTrials(source)
        interface = world.interface
        floor, fallback = interface.fixed_retreat, interface.fallback
        fit = ReplanningFit(interface, f"learner:{seed}", floor, previous={}, archives={})
        fit.advance(world, FIT_LIMIT, FIT_LIMIT)
        _, samples, rewarded = demonstrations(fit.trials, floor, fallback, seed)
        bank = build_bank(fit)
        if source.blocked or world.spent != FIT_LIMIT:
            raise ValueError("the common marker fit exceeded its budget")
        common = probe_digest(fit.trials)
    finally:
        source.close()

    markers = tested_labels(samples) if samples else ()
    variants = {"raw_history": NearestFeedback(samples, fallback, history=True)} if samples else {}
    if markers:
        variants.update(marker_positions=MarkerFeedback(samples, fallback, markers, motion=False),
                        marker_motion=MarkerFeedback(samples, fallback, markers, motion=True))
    for arm in ARMS:
        proposals = bank.copy()
        offered = arm in variants
        if offered:
            proposals["partial_pool"] = DeadlineController(variants[arm])
        screen = public(make, family, regime, f"screening:{seed}")
        try:
            selected, _ = select(CheckedTrials(screen), proposals, BUDGET.screen)
        finally:
            screen.close()
        watched, approved = score(make, family, regime, seed, proposals[selected])
        yield dict(family=family, regime=regime, draw=draw, arm=arm, common_hash=common, positives=rewarded, labels=len(samples),
                   markers=len(markers), offered=offered, used=offered and selected == "partial_pool", approved=approved,
                   selected=selected, value=watched, released=watched if approved else floor)


def study(family, shard, output):
    lock()
    rows = [row for draw in DRAWS[shard::SHARDS] for mode in REGIMES for row in case(family, mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
            cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                              **{field: sum(r[field] for r in group) for field in ("offered", "used", "approved")},
                              **{field: mean(r[field] for r in group) for field in ("positives", "markers", "labels", "value", "released")}))
    write_csv(output / "tracked-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.shard, args.output)

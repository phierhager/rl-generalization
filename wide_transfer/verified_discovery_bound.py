"""Exact experience limits for discovering a hidden rewarding command sequence."""

import argparse
import csv
from fractions import Fraction
from pathlib import Path


def cost_counts(actions, blocks, cutoff):
    """Count target sequences whose first verified success costs each number of commands."""
    if actions < 2 or not blocks or min(blocks) < 1 or cutoff < 0:
        raise ValueError("use at least two actions, positive block lengths, and a nonnegative cutoff")
    horizon = sum(blocks)
    if cutoff < horizon:
        return [0] * (cutoff + 1)
    counts = [1] + [0] * (cutoff - horizon)
    depth = 0
    for block in blocks:
        depth += block
        updated = [0] * len(counts)
        span = depth * actions ** block
        for cost in range(len(counts)):
            updated[cost] = counts[cost]
            if cost >= depth:
                updated[cost] += updated[cost - depth]
            if cost >= span:
                updated[cost] -= counts[cost - span]
        counts = updated
    return [0] * horizon + counts


def gain_fractions(actions, blocks, early, cutoff):
    """Calculate exact gain at a uniform integer clock and the final clock."""
    if not 0 <= early <= cutoff:
        raise ValueError("clock support must be nonempty and nonnegative")
    counts = cost_counts(actions, blocks, cutoff)
    targets = actions ** sum(blocks)
    covered_clocks = sum((cutoff - max(early, cost) + 1) * count for cost, count in enumerate(counts))
    hits = 0
    first_eighty = None
    for cost, count in enumerate(counts):
        hits += count
        if first_eighty is None and 5 * hits >= 4 * targets:
            first_eighty = cost
    return Fraction(covered_clocks, (cutoff - early + 1) * targets), Fraction(hits, targets), first_eighty


def report(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("horizon", "actions", "max_block", "sampled_clock_gain", "final_clock_gain",
                         "first_80pct_cutoff"))
        for horizon in (12, 24, 48):
            for stride in sorted({1, 2, 3, 4, 6, 8, horizon}):
                blocks = [min(stride, horizon - depth) for depth in range(0, horizon, stride)]
                sampled, final, first_eighty = gain_fractions(4, blocks, 1024, 8192)
                writer.writerow((horizon, 4, stride, float(sampled), float(final), first_eighty))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)

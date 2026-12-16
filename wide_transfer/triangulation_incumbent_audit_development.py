"""Certify repaired deviations against a retained supported policy."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import triangulation_hazard_repair_development as repair
from wide_transfer.study import upper_binomial


LAWS = 'weak_hub', 'two_hub'
CAPS, FITS, BASE_AUDIT, CHANGED_AUDIT, ASSESS = (512, 2048), 16, 128, 96, 96
TAIL, HARM, MARGIN = .01, .05, .02


def value_lower(values, low, high):
    return low + (high - low) * lower_mean([(value - low) / (high - low) for value in values], TAIL)


def harm_pass(values):
    upper = upper_binomial(sum(value < 0 for value in values), len(values), TAIL)
    return upper is not None and upper <= HARM


@dataclass
class Comparison:
    law: str
    draw: int
    costs: np.ndarray
    hazards: np.ndarray
    incumbent: list = field(default_factory=list)
    retained: list = field(default_factory=list)
    paired: list = field(default_factory=list)
    changed: int = 0

    def pair(self, frame):
        gain = repair.lower_gain(frame, self.costs)
        known = repair.choose(gain, ~frame.context.outside_logging)
        offered = repair.choose(gain, ~frame.hazard[self.hazards].any(axis=0)) if self.hazards.any() else None
        if offered is None or (known is not None and gain[known] >= gain[offered] - 1e-12):
            offered = known
        return known, offered

    def add(self, frame, index):
        baseline, candidate = self.pair(frame)
        changed = baseline != candidate
        self.changed += changed
        if index >= BASE_AUDIT and (not changed or len(self.paired) >= CHANGED_AUDIT):
            return
        payout = frame.payoff(self.law)
        reference = payout[baseline] if baseline is not None else 0.
        if index < BASE_AUDIT:
            self.incumbent.append(reference)
            if not changed:
                self.retained.append(reference)
        if changed and len(self.paired) < CHANGED_AUDIT:
            self.paired.append((payout[candidate], reference))

    def measure(self, cap, assessment):
        safe_baseline = harm_pass(self.incumbent) and value_lower(self.incumbent, -.25, 1.) >= MARGIN
        if self.paired:
            offered, previous = zip(*self.paired, strict=True)
            difference = value_lower([a - b for a, b in zip(offered, previous, strict=True)], -1.25, 1.25)
        else:
            offered, difference = (), -1.25
        promoted = (safe_baseline and len(self.paired) == CHANGED_AUDIT and harm_pass(self.retained)
                    and harm_pass(offered) and difference > 0.)
        gains, harms, deviations, oracle = [], 0, 0, []
        for frame in assessment:
            baseline, candidate = self.pair(frame)
            action = candidate if promoted else baseline if safe_baseline else None
            payout = frame.payoff(self.law)
            value = payout[action] if action is not None else 0.
            gains.append(value)
            harms += value < 0
            deviations += promoted and candidate != baseline
            oracle.append(max(0., payout.max()))
        return dict(law=self.law, draw=self.draw, opportunities=cap, triggered=self.changed, paired=len(self.paired),
                    candidate_losses=sum(value < 0 for value in offered), retained=len(self.retained),
                    lower_difference=difference, baseline_certified=safe_baseline, promoted=promoted,
                    oracle_fraction=sum(gains) / sum(oracle), assessment_harms=harms, assessment_changes=deviations)


def study():
    space = repair.Catalogue()
    comparisons = []
    for draw in range(FITS):
        rng = Random(f'disclosed-incumbent-audit-fitting:{draw}')
        logged, first, targeted = (tuple(space.draw(rng) for _ in range(n))
                                   for n in (repair.FITTING, repair.DETECT, repair.REPAIR))
        for law in LAWS:
            costs, hazards, detected, _ = repair.detected_model(law, space, logged, first)
            if detected:
                repair.fit_hazards(law, costs, hazards, targeted, targeted=True)
            comparisons.append(Comparison(law, draw, costs, hazards))
    assess_rng = Random('disclosed-incumbent-audit-assessment:v1')
    assessment = tuple(space.draw(assess_rng) for _ in range(ASSESS))
    rng = Random('disclosed-incumbent-audit-paired-resets:v1')
    for index in range(max(CAPS)):
        frame = space.draw(rng)
        for comparison in comparisons:
            comparison.add(frame, index)
        if index + 1 in CAPS:
            for comparison in comparisons:
                yield comparison.measure(index + 1, assessment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))

"""Validate a cheap current stratum map before reusing protected conditional harm caps."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.paired_harm_transport_development import LIMIT, TAIL, cp_lower, cp_upper


SEED, REPEATS = 2310400, 8192
BUDGETS = 65_536, 131_072, 262_144, 524_288
EPISODE_COST, REPORT_COST, CALIBRATION = 152, 2, 768
LOW_CAP, HIGH_CAP = .004, .087
OLD_MIX, OLD_DETECTION, OLD_FALSE_REPORT = .31, .88, .10
AUX_TAIL = TAIL/14


@dataclass(frozen=True)
class World:
    mixture: float
    detection: float
    false_report: float
    low: float = LOW_CAP
    high: float = HIGH_CAP
    additional_harm: float = 0.
    scope_current: bool = True

    @property
    def reference_harm(self):
        return self.low*(1.-self.mixture) + self.high*self.mixture

    @property
    def candidate_harm(self):
        return self.reference_harm + self.additional_harm


WORLDS = {
    'ordinary_mixture': World(.39, OLD_DETECTION, OLD_FALSE_REPORT),
    'high_risk_mixture': World(.76, OLD_DETECTION, OLD_FALSE_REPORT),
    'recoded_high_risk_mixture': World(.76, .12, .90),
    'recoded_ordinary_mixture': World(.39, .12, .90),
    'ambiguous_report': World(.39, .48, .48),
    'unverified_conditional_shift': World(.39, OLD_DETECTION, OLD_FALSE_REPORT,
                                          low=.048, high=.116, scope_current=False),
    'candidate_fault': World(.39, OLD_DETECTION, OLD_FALSE_REPORT, additional_harm=.035),
}


def upper_mixture(reply, low, gap):
    return np.clip((reply-low)/np.maximum(gap, 1e-12), 0., 1.)


def current_mixture(reports, count, positives, negatives):
    detection_lower = cp_lower(positives, CALIBRATION, AUX_TAIL)
    detection_upper = cp_upper(positives, CALIBRATION, AUX_TAIL)
    false_lower = cp_lower(negatives, CALIBRATION, AUX_TAIL)
    false_upper = cp_upper(negatives, CALIBRATION, AUX_TAIL)
    direct = detection_lower > false_upper
    inverse = false_lower > detection_upper
    direct_replies = cp_upper(reports, count, AUX_TAIL)
    inverse_replies = cp_upper(count-reports, count, AUX_TAIL)
    known_direct = upper_mixture(direct_replies, false_lower, detection_lower-false_lower)
    known_inverse = upper_mixture(inverse_replies, 1.-false_upper, false_upper-detection_upper)
    bound = np.where(direct, known_direct, np.where(inverse, known_inverse, 1.))
    return direct, inverse, bound


def baseline_bound(weight):
    return LOW_CAP + (HIGH_CAP-LOW_CAP)*weight


def evaluate(name, world, rng):
    report_probability = world.detection*world.mixture + world.false_report*(1.-world.mixture)
    for budget in BUDGETS:
        reports = budget//(10*REPORT_COST)
        after_report = budget - REPORT_COST*(reports + 2*CALIBRATION)
        pairs = after_report//(2*EPISODE_COST)
        after_direct, full_direct = after_report//EPISODE_COST, budget//EPISODE_COST
        replies = rng.binomial(reports, report_probability, size=REPEATS)
        positives = rng.binomial(CALIBRATION, world.detection, size=REPEATS)
        negatives = rng.binomial(CALIBRATION, world.false_report, size=REPEATS)
        joint = rng.multinomial(pairs, (world.reference_harm, world.additional_harm, 1.-world.candidate_harm),
                                size=REPEATS)
        both, extra, _ = joint.T
        direct_fallback = both + extra + rng.binomial(after_direct-pairs, world.candidate_harm, size=REPEATS)
        direct_count = direct_fallback + rng.binomial(full_direct-after_direct, world.candidate_harm, size=REPEATS)
        direct = cp_upper(direct_count, full_direct, TAIL)
        old_excess = cp_upper(extra, pairs, TAIL/2)
        static = baseline_bound(OLD_MIX)+old_excess
        historical_decode = upper_mixture(cp_upper(replies, reports, TAIL/2), OLD_FALSE_REPORT,
                                          OLD_DETECTION-OLD_FALSE_REPORT)
        frozen_decoder = baseline_bound(historical_decode)+old_excess
        oriented, inverted, mixture = current_mixture(replies, reports, positives, negatives)
        verified = oriented | inverted
        candidate = baseline_bound(mixture)+cp_upper(extra, pairs, AUX_TAIL)
        fallback = cp_upper(direct_fallback, after_direct, TAIL/2)
        unchecked_scope = np.where(verified, candidate, fallback)
        checked = unchecked_scope if world.scope_current else direct
        for label, bound in (('direct', direct), ('archived_mixture', static), ('archived_decoder', frozen_decoder),
                             ('unchecked_conditional_caps', unchecked_scope), ('checked_reweighting', checked)):
            released = int(np.count_nonzero(bound<=LIMIT))
            yield dict(world=name, method=label, budget=budget, reports=reports, calibration_per_stratum=CALIBRATION,
                       paired_rollouts=pairs*2, direct_rollouts=full_direct,
                       fallback_rollouts_after_calibration=after_direct, repeats=REPEATS,
                       scope_current=world.scope_current, true_mixture=world.mixture,
                       true_reference_harm=world.reference_harm, true_candidate_harm=world.candidate_harm,
                       oriented=int(oriented.sum()), inverted=int(inverted.sum()),
                       median_reference_cap=float(np.median(baseline_bound(mixture))),
                       median_upper=float(np.median(np.clip(bound,0.,1.))), released=released,
                       false_releases=released if world.candidate_harm>LIMIT else 0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    random = np.random.default_rng(SEED)
    write_csv(args.output, [row for name,world in WORLDS.items() for row in evaluate(name,world,random)])

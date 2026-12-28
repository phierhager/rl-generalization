"""Measure the public-information gain attainable under a shadow-loss limit."""

import argparse
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import response_generalization_panel as design
from wide_transfer.response_panel_diagnosis import COMMIT_AT, DiagnosisWitness, PAYOUT_RELIABILITY
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "delayed_diagnosis"
ARMS = ("always_commit", "pointwise_limit", "average_limit")
CALIBRATION, ASSESSMENT = 2048, 4096
HARM, CALIBRATION_HARM, ERROR = .05, .03, .05


def collect(regime, count, stream):
    environment = design.NativeEpisodes(FAMILY, regime, 0, f"shadow-diagnosis-oracle:{stream}:{regime}")
    try:
        world = CheckedTrials(environment)
        task = environment.task
        rows = []
        for draw in range(count):
            world.reset()
            start = world.spent - 1
            witness = DiagnosisWitness(task, regime)
            for _ in range(COMMIT_AT):
                _, outcome = world.step(witness.action())
                if outcome.done:
                    raise ValueError("a diagnosis witness terminated before its registered commitment")
            command = witness.action()
            success = PAYOUT_RELIABILITY * float(witness.belief.max())
            _, outcome = world.step(command)
            while not outcome.done and world.spent - start <= world.interface.horizon:
                _, outcome = world.step(witness.action())
            if (not outcome.done or environment.blocked or world.spent - start > world.interface.horizon + 1
                    or outcome.reward not in (world.interface.fixed_retreat, 1.)):
                raise ValueError("the witness left the protected assessment interface")
            rows.append(dict(draw=draw, posterior_success=success, protected_payoff=outcome.reward,
                             charged=world.spent - start))
        if environment.spent != sum(r["charged"] for r in rows):
            raise ValueError("the shared witness logs did not account for all interactions")
        return rows
    finally:
        environment.close()


def threshold(probabilities, risk, floor):
    ordered = np.sort(probabilities)[::-1]
    group_ends = np.r_[ordered[1:] < ordered[:-1], True]
    allowed = group_ends & (ordered > floor) & (np.cumsum(1. - ordered) <= risk * len(ordered))
    return float(ordered[allowed][-1]) if allowed.any() else 1.


def unidentified_goal_upper(floor, risk):
    success = PAYOUT_RELIABILITY / 2
    return min(1., risk / (1. - success)) * max(0., success - floor)


def study(regime, output):
    lock = design.lock()
    floor = design.FAMILIES[FAMILY].baseline
    fit = collect(regime, CALIBRATION, "calibration")
    tests = collect(regime, ASSESSMENT, "assessment")
    fitted = np.asarray([r["posterior_success"] for r in fit])
    probabilities = np.asarray([r["posterior_success"] for r in tests])
    paid = np.asarray([r["protected_payoff"] for r in tests])
    cutoffs = (0., .96, threshold(fitted, CALIBRATION_HARM, floor))
    tail = ERROR / (2 * len(ARMS) * len(design.regimes(FAMILY)))
    width = PAYOUT_RELIABILITY - floor
    ambiguous = unidentified_goal_upper(floor, HARM) if regime in ("stationary", "objective") else None
    ratios = []
    for arm, limit in zip(ARMS, cutoffs, strict=True):
        accept = probabilities >= limit
        marked = accept & (paid == floor)
        shadow = np.where(accept, np.where(marked, 0., paid), floor)
        protected = np.where(accept, paid, floor)
        expected = np.where(accept, probabilities, floor)
        risk_upper = upper_binomial(int(marked.sum()), ASSESSMENT, tail)
        gain = lower_mean(shadow, tail) - floor
        ratios.append(dict(regime=regime, arm=arm, lock=lock, calibration_draws=CALIBRATION,
                           calibration_interactions=sum(r["charged"] for r in fit), assessment_draws=ASSESSMENT,
                           assessment_interactions=sum(r["charged"] for r in tests), threshold=limit, commits=int(accept.sum()),
                           marked_losses=int(marked.sum()), harm_upper=risk_upper, harm_pass=risk_upper <= HARM,
                           protected_mean=float(protected.mean()), shadow_mean=float(shadow.mean()),
                           posterior_shadow_mean=float(expected.mean()), gain_fraction_lower=gain / width,
                           joint_80=risk_upper <= HARM and gain >= .8 * width,
                           joint_90=risk_upper <= HARM and gain >= .9 * width,
                           ambiguous_goal_gain_upper=ambiguous,
                           ambiguous_goal_fraction_upper=ambiguous / width if ambiguous is not None else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "calibration.csv", fit)
    write_csv(output / "assessment.csv", tests)
    write_csv(output / "cells.csv", ratios)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=design.regimes(FAMILY), required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

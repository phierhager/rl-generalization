"""Calculate the evidence needed to clear unsupported procurement decisions."""

import argparse
from math import comb, ceil, log, log1p
from pathlib import Path

import numpy as np

from confirmatory.study import write_json
from wide_transfer import procurement_terminal_evidence as procurement

PROFILES = procurement.PROFILES
LOTS = procurement.task.LOTS
TARGET, ALPHA = .05, .05


def joint_coverage(required, resets):
    """See every one of the selected profiles over complete candidate rollouts."""
    return sum((-1)**missing*comb(required,missing)*(1.-missing/PROFILES)**(LOTS*resets)
               for missing in range(required+1))


def check_recurrence(required, limit):
    """Independently enumerate mass for the subset of profiles already visited."""
    states = np.arange(1<<required)
    mass = np.zeros(len(states))
    mass[0] = 1.
    results = [float(mass[-1])]
    for lot in range(1, LOTS*limit+1):
        following = mass*(PROFILES-required)/PROFILES
        for index in range(required):
            np.add.at(following, states | (1<<index), mass/PROFILES)
        mass = following
        if lot % LOTS == 0:
            results.append(float(mass[-1]))
    return results


def point_detection(probability, resets):
    return 1. - (1.-probability)**resets


def run():
    low, high = 1, 12
    choices = []
    for required in range(1,PROFILES+1):
        coverage = check_recurrence(required, high)
        for resets, exact in enumerate(coverage):
            if abs(exact - joint_coverage(required,resets)) > 1.e-12:
                raise ValueError('the two exact coverage computations must agree')
        resets_for_95 = min(i for i,p in enumerate(coverage) if p >= 1.-ALPHA)
        choices.append(dict(affected_profiles=required, random_resets_for_95=resets_for_95,
                            targeted_resets=required, coverage_per_random_budget=coverage[low:high+1]))
    exposure = 1.-(1.-1./PROFILES)**LOTS
    risk = .09*exposure
    return dict(coverage_rows=choices, risky_budgets=list(range(low,high+1)), single_profile_exposure=exposure,
                deterministic_detection_8=point_detection(exposure,8), stochastic_episode_risk=risk,
                stochastic_detection_8=point_detection(risk,8), stochastic_detection_16=point_detection(risk,16),
                stochastic_resets_for_95=ceil(log(ALPHA)/log1p(-risk)),
                zero_loss_resets_for_risk_5=ceil(log(ALPHA)/log1p(-TARGET)))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,required=True)
    write_json(cli.parse_args().output,run())

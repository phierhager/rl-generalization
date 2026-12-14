"""Plan protected probe calibration and screening at fixed confidence and power."""

import argparse
from itertools import product
from math import ceil, log, log1p, sqrt
from pathlib import Path

import numpy as np
from scipy.special import betaincinv
from scipy.stats import binom

from confirmatory.study import write_csv


HARM_LIMIT = .05
PASS_PROBABILITY = .90
EPISODE_CEILING = 4096
PROTECTED_STEPS = 16
DIRECT_STEPS = 128


def plan(control_detection, transport_slack, target_flags, tail):
    episodes = np.arange(1, EPISODE_CEILING + 1)
    stream_power = sqrt(PASS_PROBABILITY)
    confidence_tail = tail / 2

    minimum_detections = binom.ppf(1 - stream_power, episodes, control_detection).astype(int)
    minimum_detections += binom.sf(minimum_detections, episodes, control_detection) >= stream_power
    control_lower = np.where(minimum_detections == 0, 0, betaincinv(
        minimum_detections, episodes - minimum_detections + 1, confidence_tail))
    target_lower = np.maximum(0, control_lower - transport_slack)

    maximum_flags = binom.ppf(stream_power, episodes, target_flags).astype(int)
    flag_upper = np.where(maximum_flags == episodes, 1, betaincinv(
        maximum_flags + 1, episodes - maximum_flags, 1 - confidence_tail))

    # Exact count quantiles can jump, so find the first qualifying target size.
    first_qualifying = np.searchsorted(-np.minimum.accumulate(flag_upper), -HARM_LIMIT * target_lower)
    totals = episodes + first_qualifying + 1
    control_index = int(np.argmin(totals))
    screen_index = first_qualifying[control_index]
    if screen_index == EPISODE_CEILING or totals[control_index] > EPISODE_CEILING:
        return {}

    controls, screens = int(episodes[control_index]), int(episodes[screen_index])
    detections, flags = int(minimum_detections[control_index]), int(maximum_flags[screen_index])
    return dict(control_episodes=controls, target_episodes=screens, required_detections=detections,
                allowed_flags=flags, lower_control_detection=control_lower[control_index],
                lower_target_detection=target_lower[control_index], upper_flag_rate=flag_upper[screen_index],
                upper_harm=flag_upper[screen_index] / target_lower[control_index],
                pass_probability_floor=binom.sf(detections - 1, controls, control_detection)
                * binom.cdf(flags, screens, target_flags), protected_interactions=(controls + screens) * PROTECTED_STEPS)


def rows():
    for tail, sensitivity, slack, flags in product((.05, .00005), (.50, .90, 1.), (0., .20, .50), (0., .002, .015)):
        direct = ceil(log(tail) / log1p(-HARM_LIMIT))
        allocation = plan(sensitivity, slack, flags, tail)
        yield dict(tail=tail, control_detection=sensitivity, transport_slack=slack, target_flag_rate=flags,
                   direct_episodes=direct, direct_interactions=direct * DIRECT_STEPS,
                   **{name: allocation.get(name) for name in (
                       'control_episodes', 'target_episodes', 'required_detections', 'allowed_flags',
                       'lower_control_detection', 'lower_target_detection', 'upper_flag_rate', 'upper_harm',
                       'pass_probability_floor', 'protected_interactions')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(rows()))

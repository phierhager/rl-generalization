"""Upper-bound payoff from phase-blind torque schedules in the registered absorber."""

import argparse
from itertools import combinations
from math import hypot, sqrt
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.persistent_event_external_tasks import WAVE, ResonantAbsorber, evolve


INITIAL_RADIUS = hypot(.12, .10)
DISTURBANCE = .025
WEIGHT, ENERGY_SCALE = .30, .16


def forcing_path(phase, damping, horizon):
    position = velocity = 0.
    states = []
    for step in range(horizon):
        position, velocity = evolve(position, velocity, WAVE[(phase+step) % len(WAVE)], damping)
        states.append((position, velocity))
    return states


def pair_distance(left, right):
    return sqrt(sum((a-c)**2+WEIGHT*(b-d)**2 for (a, b), (c, d) in zip(left, right, strict=True)))


def compatible_phases(distances, count, radius):
    for size in range(count, 0, -1):
        for phases in combinations(range(count), size):
            if all(distances[pair] <= 2*radius+1e-12 for pair in combinations(phases, 2)):
                return size
    raise ValueError('the registered phase alphabet must contain a feasible singleton')


def bound(damping):
    horizon = ResonantAbsorber.horizon-1
    count = len(WAVE)
    paths = [forcing_path(phase, damping, horizon) for phase in range(count)]
    distances = {(a, b): pair_distance(paths[a], paths[b]) for a, b in combinations(range(count), 2)}
    contraction = damping*hypot(.84, .54)
    noise = sqrt(sum((contraction**t*INITIAL_RADIUS+DISTURBANCE*(1-contraction**t)/(1-contraction))**2
                     for t in range(1, horizon+1)))
    score_radius = sqrt(ENERGY_SCALE*horizon)

    def crossing(distance):
        excess = max(0., distance/2-noise)
        return max(0., 1-(excess/score_radius)**2)

    cuts = sorted({0., 1., *(crossing(distance) for distance in distances.values())})
    upper = 0.
    for lower, higher in zip(cuts, cuts[1:]):
        height = (lower+higher)/2
        radius = score_radius*sqrt(1-height)+noise
        upper += (higher-lower)*compatible_phases(distances, count, radius)/count
    result = dict(damping=damping, disturbance_radius=noise, score_radius=score_radius,
                  max_phase_separation=max(distances.values()), raw_gain_upper=upper, offered_gain_upper=OPERATIONAL*upper)
    for target in (80, 90):
        separation = max(0., target/(100*OPERATIONAL)-upper)
        result[f'necessary_phase_posterior_tv_{target}'] = separation
        result[f'necessary_phase_information_nats_{target}'] = 2*separation**2
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    output = parser.parse_args().output
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, [bound(damping) for damping in (.89, .84)])

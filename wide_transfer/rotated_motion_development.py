"""Check contact forecasts when the observed motion coordinates have been mixed."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import piecewise_motion_development as motion


PHASES = np.linspace(0., np.pi, 12, endpoint=False)
DRAWS = range(2099600, 2099608)


@dataclass(frozen=True)
class ProjectedPredictor:
    base: np.ndarray
    normal: np.ndarray
    knots: np.ndarray
    pieces: tuple

    def predict(self, states, controls):
        design = motion.features(states, controls)
        output = design @ self.base
        choices = np.searchsorted(self.knots, output @ self.normal)
        for zone, coefficients in enumerate(self.pieces):
            selected = choices == zone
            output[selected] = design[selected] @ coefficients
        return output


def observation_map(draw, mixed):
    rng = np.random.default_rng(draw)
    scale = np.diag(np.exp(rng.uniform(-1.1, 1.1, size=2)))
    if mixed:
        phase = rng.uniform(.25, np.pi - .25)
        turn = np.array(((np.cos(phase), -np.sin(phase)), (np.sin(phase), np.cos(phase))))
        scale = turn @ scale @ np.array(((1., rng.uniform(-.45, .45)), (0., 1.)))
    return scale, rng.uniform(-2., 2., size=2)


def whiten(fit, transform, offset):
    observations = fit[0] @ transform + offset
    complete = observations.reshape(-1, observations.shape[-1])
    center = complete.mean(axis=0)
    values, axes = np.linalg.eigh(np.cov(complete, rowvar=False))
    return center, (axes * (np.maximum(values, 1.e-10) ** -.5)) @ axes.T


def recode(data, transform, offset, center, scaling):
    states, actions = data
    return (states @ transform + offset - center) @ scaling, actions


def directions(inputs, targets, baseline):
    outputs = inputs @ baseline
    errors = np.square(outputs - targets).sum(axis=1)
    outlying = outputs[errors >= np.quantile(errors, .90)]
    _, learned = np.linalg.eigh(np.cov(outlying, rowvar=False) - np.cov(outputs, rowvar=False))
    return (*learned.T, *np.column_stack((np.cos(PHASES), np.sin(PHASES))))


def models(data):
    inputs, targets = motion.transitions(data)
    center = motion.free_flight(inputs, targets)
    outputs = inputs @ center
    for direction in directions(inputs, targets, center):
        order = outputs @ direction
        for strength in (.025, .05, .10, .15, .20):
            cutoffs = np.quantile(order, (strength, 1. - strength))
            groups = np.searchsorted(cutoffs, order)
            if min(np.bincount(groups, minlength=3)) < 32:
                continue
            pieces = tuple(motion.affine(inputs[groups == key], targets[groups == key]) for key in range(3))
            yield ProjectedPredictor(center, direction, cutoffs, pieces)


def comparison(family, edited, masked, mixed, draw):
    seed = f'disclosed-mixed-motion:{family}:{edited}:{draw}'
    train = motion.generate(family, edited, masked=masked, burst=1, count=64, seed=f'{seed}:fit')
    select = motion.generate(family, edited, masked=masked, burst=2, count=32, seed=f'{seed}:select')
    transform, offset = observation_map(draw, mixed)
    center, scaling = whiten(train, transform, offset)
    basis = transform, offset, center, scaling
    data, validation = recode(train, *basis), recode(select, *basis)
    aligned = min(motion.candidates(data), key=lambda option: motion.forecast_error(validation, option))
    projected = min((aligned, *models(data)), key=lambda option: motion.forecast_error(validation, option))
    for burst in (1, 3):
        held = motion.generate(family, edited, masked=masked, burst=burst, count=64, seed=f'{seed}:held:{burst}')
        test = recode(held, *basis)
        persistence = motion.forecast_error(test)
        yield dict(family=family, dynamics_edit=edited, masked=masked, mixed_coordinates=mixed, draw=draw,
                   burst=burst, axis_ratio=motion.forecast_error(test, aligned) / persistence,
                   direction_ratio=motion.forecast_error(test, projected) / persistence,
                   selected_direction=isinstance(projected, ProjectedPredictor))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, [row for case in product(motion.MODELS, (False, True), (False, True), (False, True), DRAWS)
                            for row in comparison(*case)])

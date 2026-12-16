"""Test whether a contact-dependent transition improves forecasts in disclosed motion systems."""

import argparse
from dataclasses import dataclass
import hashlib
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.event_motion_external_tasks import rail_motion
from wide_transfer.public_program_external_tasks import coast
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE


MODELS = {'rail': (rail_motion, .68, .20, .007), 'slosh': (coast, .19, .054, .011)}
COMMANDS = (KEEP, REVERSE, SECURE)
PATH = 24
FORECAST = 8
DRAWS = range(2099000, 2099008)


def generate(family, changed, *, masked, burst, count, seed):
    transition, radius, speed, noise = MODELS[family]
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], 'big'))
    paths = []
    controls = rng.integers(len(COMMANDS), size=(count, (PATH + burst - 1) // burst)).repeat(burst, axis=1)[:, :PATH]
    for commands in controls:
        current = rng.uniform(-radius, radius), rng.uniform(-speed, speed)
        rows = [current]
        for command in commands:
            current = transition(*current, COMMANDS[command], changed, rng.uniform(-noise, noise))
            rows.append(current)
        observations = np.rint(64. * np.asarray(rows)) / 64.
        if masked:
            positions = observations[:, 0]
            observations = np.column_stack((positions[1:], np.diff(positions)))
        paths.append(observations)
    return np.asarray(paths), controls[:, 1:] if masked else controls


def features(states, controls):
    return np.column_stack((np.ones(len(states)), states, controls == 1, controls == 2))


def transitions(data):
    states, controls = data
    inputs = features(states[:, :-1].reshape(-1, states.shape[-1]), controls.ravel())
    return inputs, states[:, 1:].reshape(-1, states.shape[-1])


def affine(inputs, targets):
    return np.linalg.lstsq(inputs, targets, rcond=None)[0]


def free_flight(inputs, targets):
    estimate = affine(inputs, targets)
    for _ in range(5):
        error = np.square(inputs @ estimate - targets).sum(axis=1)
        central = error <= np.quantile(error, .85)
        estimate = affine(inputs[central], targets[central])
    return estimate


@dataclass(frozen=True)
class Predictor:
    affine: np.ndarray
    gate: int | None = None
    knots: tuple = ()
    pieces: tuple = ()

    def predict(self, states, controls):
        inputs = features(states, controls)
        outputs = inputs @ self.affine
        if self.gate is not None:
            zones = np.searchsorted(self.knots, outputs[:, self.gate])
            for zone, coefficients in enumerate(self.pieces):
                selected = zones == zone
                outputs[selected] = inputs[selected] @ coefficients
        return outputs


def candidates(data):
    inputs, targets = transitions(data)
    yield Predictor(affine(inputs, targets))
    free = free_flight(inputs, targets)
    estimates = inputs @ free
    for axis in range(targets.shape[1]):
        for quantile in (.025, .05, .10, .15, .20):
            knots = tuple(np.quantile(estimates[:, axis], (quantile, 1. - quantile)))
            zones = np.searchsorted(knots, estimates[:, axis])
            if min(np.bincount(zones, minlength=3)) < 32:
                continue
            pieces = tuple(affine(inputs[zones == zone], targets[zones == zone]) for zone in range(3))
            yield Predictor(free, axis, knots, pieces)


def forecast_error(data, model=None):
    readings, controls = data
    last = controls.shape[1] - FORECAST + 1
    start = readings[:, :last].reshape(-1, readings.shape[-1])
    actual = readings[:, FORECAST:].reshape(start.shape)
    forecast = start
    if model is not None:
        for tick in range(FORECAST):
            forecast = model.predict(forecast, controls[:, tick:tick + last].ravel())
    return float(np.square(forecast - actual).mean())


def compare(family, changed, masked, draw):
    seed = f'disclosed-piecewise-motion:{family}:{changed}:{draw}'
    fitting = generate(family, changed, masked=masked, burst=1, count=64, seed=f'{seed}:fit')
    validation = generate(family, changed, masked=masked, burst=2, count=32, seed=f'{seed}:selection')
    global_affine, *models = candidates(fitting)
    selected = min((global_affine, *models), key=lambda option: forecast_error(validation, option))
    for burst in (1, 3):
        test = generate(family, changed, masked=masked, burst=burst, count=64, seed=f'{seed}:held:{burst}')
        scale = forecast_error(test)
        yield dict(family=family, dynamics_edit=changed, masked=masked, draw=draw, held_command_burst=burst,
                   horizon=FORECAST, affine_ratio=forecast_error(test, global_affine) / scale,
                   selected_ratio=forecast_error(test, selected) / scale, pieces=len(selected.pieces),
                   split_axis=selected.gate, validation_ratio=forecast_error(validation, selected) / forecast_error(validation))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, [row for identity in product(MODELS, (False, True), (False, True), DRAWS)
                            for row in compare(*identity)])

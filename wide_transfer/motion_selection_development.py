"""Measure whether optimizing a learned motion model invalidates a transferable error margin."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import piecewise_motion_development as motion


HORIZONS = (8, 16)
SEARCH = (1, 8, 32, 128)
BURSTS = (1, 4)
CONTEXTS = 24
NOISE_REPEATS = 4
DRAWS = range(8)
MODELS = 'affine', 'selected_local'


def payoff(states, goal):
    position, velocity = states.T
    loss = 4. * (np.maximum(0., np.abs(position - goal) - .08) + np.maximum(0., np.abs(velocity) - .08))
    return np.maximum(0., 1. - loss)


def rollout(initial, controls, model):
    state = np.broadcast_to(initial, (len(controls), len(initial))).copy()
    for tick in controls.T:
        state = model.predict(state, tick)
    return state


def realized(family, changed, initial, controls, winds, goal):
    transition = motion.MODELS[family][0]
    values = []
    for noise in winds:
        outcomes = []
        for sequence in controls:
            state = initial
            for action, wind in zip(sequence, noise, strict=True):
                state = transition(*state, motion.COMMANDS[action], changed, wind)
            outcomes.append(state)
        values.append(payoff(np.asarray(outcomes), goal))
    return np.mean(values, axis=0)


@dataclass
class Bank:
    predictions: np.ndarray
    outcomes: np.ndarray
    disagreement: np.ndarray | None = None

    def sampled(self, search):
        predictions = self.predictions[:search]
        outcomes = self.outcomes[:search]
        index = predictions.argmax()
        return predictions[index], outcomes[index], max(0., outcomes.max())


def choose_models(data, validation):
    base, *others = motion.candidates(data)
    return base, min((base, *others), key=lambda candidate: motion.forecast_error(validation, candidate))


def advantage(initial, controls, model, goal):
    predicted = payoff(rollout(initial, controls, model), goal)
    return predicted[1:] - predicted[0]


def candidate_banks(cohort, family, changed, draw, *, ensemble=False):
    seed = f'disclosed-motion-selection:{cohort}:{family}:{changed}:{draw}'
    train = motion.generate(family, changed, masked=False, burst=1, count=64, seed=f'{seed}:fit')
    valid = motion.generate(family, changed, masked=False, burst=2, count=32, seed=f'{seed}:validate')
    fitted = choose_models(train, valid)
    alternatives = tuple(choose_models(tuple(values[part::2] for values in train), valid)
                         for part in range(2)) if ensemble else ()
    family_id = tuple(motion.MODELS).index(family)
    rng = np.random.default_rng(np.random.SeedSequence((60261, int(cohort == 'assessment'), family_id, int(changed), draw)))
    _, radius, speed, noise = motion.MODELS[family]
    for horizon, burst, _context in product(HORIZONS, BURSTS, range(CONTEXTS)):
        initial = rng.uniform(-radius, radius), rng.uniform(-speed, speed)
        goal = rng.choice((-.54, -.31, .31, .54))
        bank = rng.integers(len(motion.COMMANDS), size=(max(SEARCH), (horizon + burst - 1) // burst))
        controls = np.vstack((np.zeros(horizon, dtype=int), bank.repeat(burst, axis=1)[:, :horizon]))
        winds = rng.uniform(-noise, noise, size=(NOISE_REPEATS, horizon))
        values = realized(family, changed, initial, controls, winds, goal)
        outcomes = values[1:] - values[0]
        for index, (label, model) in enumerate(zip(MODELS, fitted, strict=True)):
            predicted = advantage(initial, controls, model, goal)
            disagreement = None
            if ensemble:
                alternatives_values = [advantage(initial, controls, fold[index], goal) for fold in alternatives]
                disagreement = np.max(np.abs(np.stack(alternatives_values) - predicted), axis=0)
            yield (family, changed, horizon, burst, label), Bank(predicted, outcomes, disagreement)


def study():
    development, test = defaultdict(list), defaultdict(list)
    for cohort, groups in (('development', development), ('assessment', test)):
        for identity in product(motion.MODELS, (False, True), DRAWS):
            for key, bank in candidate_banks(cohort, *identity):
                groups[key].append(bank)
    for (family, changed, horizon, burst, label), assessments in sorted(test.items()):
        calibration = [
            bank for (other, _, length, held, model), banks in development.items()
            if other != family and (length, held, model) == (horizon, burst, label)
            for bank in banks
        ]
        for search in SEARCH:
            context_errors = np.concatenate([item.predictions[:search] - item.outcomes[:search] for item in calibration])
            optimized = [item.sampled(search) for item in calibration]
            selected_errors = [forecast - outcome for forecast, outcome, _ in optimized]
            marginal = max(0., float(np.quantile(context_errors, .95, method='higher')))
            after_search = max(0., float(np.quantile(selected_errors, .95, method='higher')))
            forecasts, observed, oracle = np.asarray([item.sampled(search) for item in assessments]).T
            for rule, margin in (('point_gain', 0.), ('marginal_error', marginal), ('selected_error', after_search)):
                released = forecasts > margin
                harmful = (observed < -1.e-12) & released
                gain = float(observed[released].sum())
                yield dict(family=family, dynamics_edit=changed, model=label, horizon=horizon, burst=burst,
                           search=search, rule=rule, threshold=margin, test_contexts=len(assessments),
                           development_contexts=len(calibration), selection_optimism=float((forecasts - observed).mean()),
                           deployed=int(released.sum()), harmful=int(harmful.sum()),
                           gain_per_context=gain / len(assessments),
                           bank_improvement_fraction=gain / oracle.sum() if oracle.sum() > 0 else None)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.output, list(study()))

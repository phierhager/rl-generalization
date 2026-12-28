"""Check a common set of categorical effects when commands have stochastic outcomes."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import beta

from wide_transfer.spatial_hypotheses import Agreement
from wide_transfer.spatial_permutation import Permutation


def modal_effect(rows):
    before, after = (np.asarray(column) for column in zip(*rows, strict=True))
    support = (after[:, :, None] == before[:, None, :]).sum(axis=0)
    destinations, sources = linear_sum_assignment(support, maximize=True)
    return Permutation(sources, np.eye(len(sources), dtype=bool)[sources])


def lower_event(hits, samples, tail):
    return float(beta.ppf(tail, hits, samples - hits + 1)) if hits else 0.0


@dataclass(frozen=True)
class ResponseSet:
    nominal: Agreement
    alternates: tuple
    nominal_lower: float
    covered_lower: float

    def predict(self, observation):
        return self.nominal.predict(observation)

    def successors(self, observation):
        states = {}
        for effect in (self.nominal, *self.alternates):
            state, valid = effect.predict(observation)
            if valid:
                states.setdefault(state.tobytes(), state)
        return tuple(states.values())


def checked_responses(first, second, calibration, actions, alpha=0.05, nominal_floor=0.50, covered_floor=0.80):
    """Freeze candidate effects on two episode folds before checking their probabilities."""
    if not actions:
        return {}
    effects = {action: Agreement((modal_effect(first[action]), modal_effect(second[action]))) for action in actions
               if min(len(first[action]), len(second[action])) >= 3}
    return calibrate_responses(effects, calibration, len(actions), alpha, nominal_floor, covered_floor)


def calibrate_responses(effects, calibration, tested, alpha=0.05, nominal_floor=0.50, covered_floor=0.80, attempts=None):
    tail = alpha / (2 * tested)
    checked = {}
    for index, (action, model) in enumerate(effects.items()):
        examples = calibration[action]
        if not examples:
            continue
        before, after = (np.asarray(column) for column in zip(*examples, strict=True))
        forecasts = [effect.predict(before) for effect in effects.values()]
        hits = [valid & (predicted == after).all(axis=1) for predicted, valid in forecasts]
        count = len(examples) if attempts is None else attempts
        nominal = lower_event(int(hits[index].sum()), count, tail)
        covered = lower_event(int(np.any(hits, axis=0).sum()), count, tail)
        if nominal >= nominal_floor and covered >= covered_floor:
            checked[action] = ResponseSet(model, tuple(effect for other, effect in effects.items() if other != action),
                                          nominal, covered)
    return checked

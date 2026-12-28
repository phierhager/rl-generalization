"""Compare learned multi-step action effects with repeated one-step forecasts."""

import numpy as np

from wide_transfer.numeric_goal_development import projected_metric
from wide_transfer.numerical_mpc_development import regress


DURATIONS = (1, 2, 4, 8)
BEAM = 4
DEPTH = 3


def design(state, action):
    jointly = state[..., :, None] * action[..., None, :]
    return np.concatenate((np.ones(state.shape[:-1] + (1,)), state, action, jointly.reshape(*state.shape[:-1], -1)), axis=-1)


class TemporalEffects:
    def __init__(self, examples, goals, commands):
        self.commands = np.asarray(commands)
        primitive = [row for fold in examples[1][:2] for row in fold]
        self.valid = False
        if not all(examples[1][:2]) or not all(goals):
            return
        encoded = np.asarray([sample[0] for sample in primitive])
        low, center, high = np.quantile(encoded, (.10, .50, .90), axis=0)
        self.center, self.scale = center, np.maximum(high - low, .025)
        encoded = self.encode(encoded)
        self.low, self.high = encoded.min(axis=0) - .1, encoded.max(axis=0) + .1
        self.goals = [self.encode(np.asarray(group)) for group in goals]
        target = np.concatenate(self.goals).mean(axis=0)
        background = [self.encode(np.asarray([row[0] for row in fold])) for fold in examples[1][:2]]
        self.weights, self.dimension = projected_metric(background, self.goals, target)
        self.target = target
        if self.weights is None:
            return
        self.fit, self.errors, self.held_out = {}, {}, {}
        for duration in DURATIONS:
            folds = examples[duration]
            if min(len(fold) for fold in folds) < 12:
                continue
            fits = []
            for fold in folds[:2]:
                before, actions, after = self.unpack(fold)
                fits.append(regress(design(before, actions), after - before, np.ones(len(before)), 2.0))
            self.fit[duration] = np.asarray(fits)
            if 1 not in self.fit:
                continue
            before, actions, after = self.unpack(folds[2])
            initial = np.broadcast_to(before, (2, *before.shape)).copy()
            controls = np.broadcast_to(actions, (*initial.shape[:-1], actions.shape[-1]))
            true_value = self.distance(after)
            for direct in (False, True):
                predicted = self.predict(initial, controls, duration, direct)
                residuals = np.max(np.abs(self.distance(predicted) - true_value), axis=0)
                self.errors[duration, direct] = float(np.quantile(residuals, .80))
                self.held_out[duration, direct] = float(np.median(residuals))
        self.valid = bool(self.fit and self.errors)

    def encode(self, states):
        return (states - self.center) / self.scale

    def unpack(self, rows):
        current, action, following = (np.asarray(column) for column in zip(*rows, strict=True))
        return self.encode(current), self.commands[action], self.encode(following)

    def distance(self, states):
        center = states - self.target
        return np.einsum("...i,ij,...j->...", center, self.weights, center)

    def predict(self, state, actions, duration, direct):
        coefficients = self.fit[duration if direct else 1]
        for _ in range(1 if direct else duration):
            change = np.einsum("mni,mij->mnj", design(state, actions), coefficients)
            state = np.clip(state + change, self.low, self.high)
        return state

    def plan(self, observation, remaining, direct):
        if not self.valid:
            return None
        current = self.encode(np.asarray(observation))
        states = np.broadcast_to(current, (2, 1, len(current))).copy()
        paths, times, penalties = [()], np.zeros(1, dtype=int), np.zeros(1)
        best, selected = float(self.distance(current)), None
        actions = np.tile(self.commands, (2, 1, 1))
        count = len(self.commands)
        for _ in range(DEPTH):
            forecasts, candidates, clocks, errors = [], [], [], []
            for duration in self.fit:
                eligible = np.flatnonzero(times + duration < remaining)
                if not len(eligible):
                    continue
                starts = np.repeat(states[:, eligible], count, axis=1)
                forecast = self.predict(starts, np.tile(actions, (1, len(eligible), 1)), duration, direct)
                forecasts.append(forecast)
                candidates.extend((*paths[index], (action, duration)) for index in eligible for action in range(count))
                clocks.extend(np.repeat(times[eligible] + duration, count))
                errors.extend(np.repeat(penalties[eligible] + self.errors[duration, direct], count))
            if not candidates:
                break
            expanded = np.concatenate(forecasts, axis=1)
            rank = self.distance(expanded).max(axis=0) + 0.2 * np.asarray(errors)
            keep = np.argsort(rank, kind="stable")[:BEAM]
            if rank[keep[0]] < best:
                best, selected = float(rank[keep[0]]), candidates[keep[0]][0]
            states = expanded[:, keep]
            paths, times, penalties = [candidates[i] for i in keep], np.asarray(clocks)[keep], np.asarray(errors)[keep]
        return selected

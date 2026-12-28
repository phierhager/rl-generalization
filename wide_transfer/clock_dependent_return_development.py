"""Compare clock-conditioned and stationary return models with matched protected data."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import delayed_reward_contrast_development as reward
from wide_transfer import protected_excitation_external as disclosed
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


feedback = reward.feedback
FAMILIES = disclosed.tasks.MODES, disclosed.tasks.LATCH
ARMS = 'stationary_return', 'clock_quarters', 'clock_harmonics'
FIT, CHECK, PERIODS = 64, 16, (4, 8, 16, 32)


def temporal_features(horizon):
    age = np.arange(horizon)
    ones = np.ones(horizon)
    elapsed = 2 * age / horizon - 1.
    quarters = (4 * age // horizon)
    fourier = [function(2. * np.pi * age / period) for period in PERIODS for function in (np.sin, np.cos)]
    return {
        'stationary_return': ones[:, None],
        'clock_quarters': np.stack([ones, *(1. * (quarters == quarter) - .25 for quarter in range(4))], axis=1),
        'clock_harmonics': np.stack([ones, elapsed, *fourier], axis=1),
    }


def fit(episodes, spec, delay, basis):
    rows = np.zeros((len(episodes), len(basis[0]), spec.size))
    payoffs = np.array([payout for _, _, payout in episodes])
    for repeat, (words, commands, _) in enumerate(episodes):
        for age, action in enumerate(commands):
            latency = delay.get(words[age], 0) if isinstance(delay, dict) else delay
            word = feedback.current_state(words[age], commands[max(0, age - latency):age], spec.dynamics)
            active = spec.terms.get((word, action))
            if active is not None:
                rows[repeat][:, active] += basis[age, :, None] / len(commands)
    design = rows.reshape(len(episodes), -1)
    centered = design - design.mean(axis=0)
    residual = payoffs - payoffs.mean()
    score = np.linalg.solve(centered @ centered.T + .005 * np.eye(len(episodes)), residual)
    return (centered.T @ score).reshape(rows.shape[1:])


class ClockActor(feedback.Actor):
    def __init__(self, fallback, delay, spec, basis, coefficients):
        super().__init__(fallback, delay, {}, spec.dynamics)
        self.spec = spec
        self.time_weights = basis @ coefficients

    def start(self, observation):
        return super().start(observation), 0

    def advance(self, history, command, observation):
        state, age = history
        return super().advance(state, command, observation), age + 1

    def action(self, history, remaining, abort=False):
        if abort:
            return self.fallback
        state, age = history
        word = feedback.current_state(*state, self.transitions)
        if word not in self.spec.words:
            return KEEP
        weights = self.time_weights[age]
        return max(self.spec.commands, key=lambda command: sum(weights[self.spec.terms[word, command]]))


def compare(identity, *, fit_episodes=FIT, check_episodes=CHECK):
    family, law, draw = identity
    seed = f'disclosed-clock-return-features:{family}:{draw}'
    required = fit_episodes + check_episodes
    episodes, commands, charge, scope = feedback.gather(
        disclosed, family, law, f'{seed}:fitting', required,
        lambda available, fallback: feedback.Uniform(available, fallback, f'{seed}:fitting'))
    if len(episodes) != required:
        raise ValueError('both fits need the same authenticated complete episodes')
    learning, checking = episodes[:fit_episodes], episodes[fit_episodes:]
    labels = {word for path, _, _ in learning for word in path}
    tables = [feedback.transition_map(feedback.transition_rows(learning, delay), 8) for delay in feedback.DELAYS]
    checked = [feedback.predict_score(feedback.transition_rows(checking, delay), transition, len(labels))
               for delay, transition in zip(feedback.DELAYS, tables, strict=True)]
    delay = max(feedback.DELAYS, key=checked.__getitem__)
    spec = reward.ReturnDesign(commands, {key: feedback.modal(counts) for key, counts in tables[delay].items()})
    features = temporal_features(disclosed.FAMILIES[family].horizon)
    rows = []
    for arm in ARMS:
        basis = features[arm]
        coefficients = fit(learning, spec, delay, basis)

        def operator(_commands, fallback):
            return ClockActor(fallback, delay, spec, basis, coefficients)

        tested, _, _, failed = feedback.gather(disclosed, family, law, f'{seed}:assessment', feedback.ASSESS, operator)
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, delay=delay, charge=charge,
                         scope_failure=scope or failed, gain=mean(value for _, _, value in tested)))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=12)
    parser.add_argument('--fit-episodes', type=int, default=FIT)
    parser.add_argument('--check-episodes', type=int, default=CHECK)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if min(args.fit_episodes, args.check_episodes) < 1:
        parser.error('fit and validation both require protected outcomes')
    roster = product(FAMILIES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        check = partial(compare, fit_episodes=args.fit_episodes, check_episodes=args.check_episodes)
        write_csv(args.output, [row for group in pool.map(check, roster) for row in group])

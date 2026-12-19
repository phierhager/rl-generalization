"""Fit terminal return directions from the actual random draws in a repeated scout."""

import numpy as np

from wide_transfer import history_return_contrast_development as model
from wide_transfer.repeated_assignment_credit import outcomes


def episode_score(episode, public, commands, mode):
    observations, actions, _ = episode
    choices = {action: index for index, action in enumerate(commands)}
    codes = np.eye(len(commands)) - 1. / len(commands)
    width = public.features(0, public.zero, mode).size
    score = np.zeros((width, len(commands)))
    seen = {}
    previous, decay = None, public.zero
    for reading, action in zip(observations[:len(actions)], actions, strict=True):
        word = public.word(reading)
        if action in choices:
            context = reading, previous
            if context not in seen:
                seen[context] = action
                score += np.outer(public.features(word, decay, mode), codes[choices[action]])
            elif seen[context] != action:
                raise ValueError('the logged behavior changed a bound action within an episode')
        previous, decay = reading, public.update(decay, word)
    return score


def fit_returns(data, commands, mode, horizon):
    """Use the existing history basis and ridge budget with first-assignment scores."""
    public = model.public_features(data)
    scores = np.asarray([episode_score(episode, public, commands, mode) for episode in data]) / horizon
    matrix = scores.reshape(len(data), -1)
    matrix -= matrix.mean(axis=0)
    gains = np.asarray([episode[-1] for episode in data])
    centered = gains - gains.mean()
    weights = matrix.T @ np.linalg.solve(matrix @ matrix.T + model.PENALTY * np.eye(len(data)), centered)
    return public, weights.reshape(scores.shape[1:])


def engineering():
    """Check the exact sign reversal and reject an episode outside the assignment law."""
    padded, active, bypass = 0, 1, 127
    available = (-1, 1)
    for horizon in (2, 8, 32, 128):
        rows = []
        for action, visits, gain, _ in outcomes(horizon):
            observations = (padded, active) * visits
            commands = (bypass, action) * visits
            rows.append((observations, commands, gain))
        fixed, new_weights = fit_returns(rows, available, model.CONSTANT, 2 * horizon)
        _, old_weights = model.fit_returns(rows, available, model.CONSTANT, 2 * horizon)
        if new_weights[0, 1] <= new_weights[0, 0] or old_weights[0, 1] >= old_weights[0, 0]:
            raise ValueError('credit must reproduce the correct and reversed assignment directions')
        scores = [episode_score(row, fixed, available, model.CONSTANT) for row in rows]
        if any(not np.array_equal(score, [[-.5, .5]] if row[1][1] == 1 else [[.5, -.5]])
               for row, score in zip(rows, scores, strict=True)):
            raise ValueError('each random binding must contribute one centered contrast')
    altered = ((padded, active, padded, active), (bypass, 1, bypass, -1), .5)
    try:
        episode_score(altered, fixed, available, model.CONSTANT)
    except ValueError:
        return
    raise ValueError('a repeated binding change was accepted as randomized source evidence')


if __name__ == '__main__':
    engineering()
    print('All four exact fixtures recovered the randomized gain direction and checked bound-action reuse.')

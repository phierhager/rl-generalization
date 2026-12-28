"""Log protected assignments without repeating the preceding task command."""

from unittest.mock import patch

import numpy as np

from wide_transfer import protected_transition_credit as credit
from wide_transfer.interventional_motion import Uniform


class Nonrepeating(Uniform):
    def start(self, _observation):
        return None

    def advance(self, _previous, action, _observation):
        return action

    def action(self, previous, _remaining, abort=False):
        if abort:
            return self.fallback
        return self.random.choice(tuple(action for action in self.commands if action != previous))


def collect(*args, **kwargs):
    with patch.object(credit, 'Uniform', Nonrepeating):
        experience, proof = credit.collect(*args, **kwargs)
    if experience is not None and np.any(experience.actions[:, 1:] == experience.actions[:, :-1]):
        return None, dict(proof, status='assignment_mismatch')
    return experience, proof


def centered_visits(experience):
    """Subtract the logged propensity given the command actually taken one step earlier."""
    n, size, actions = len(experience.states), len(experience.labels), len(experience.commands)
    rows = np.arange(n)
    visits = np.zeros((n, size, actions))
    state = experience.states[:, :-1]
    np.add.at(visits, (rows[:, None], state, experience.actions), 1.)
    np.add.at(visits, (rows, state[:, 0]), -1./actions)
    later = np.zeros((n, size))
    np.add.at(later, (rows[:, None], state[:, 1:]), 1./(actions - 1))
    visits -= later[:, :, None]
    np.add.at(visits, (rows[:, None], state[:, 1:], experience.actions[:, :-1]), 1./(actions - 1))
    return visits


def action_contrast(experience, observed, features):
    n, actions = len(experience.states), len(experience.commands)
    design = (centered_visits(experience).transpose(0, 2, 1) @ features).reshape(n, -1)
    reward = features @ credit.regression(design, experience.gains).reshape(actions, -1).T
    return credit.greedy(reward, observed.sum(axis=2) >= credit.MIN_PAIR)[None, :]


def fit(experience):
    with patch.object(credit, 'action_contrast', action_contrast):
        return credit.fit(experience)

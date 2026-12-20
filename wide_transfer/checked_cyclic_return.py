"""Fit terminal credit on recurring directions of a checked public state."""

from collections import Counter
from dataclasses import dataclass

import numpy as np

from wide_transfer import action_history_return_fit as credit
from wide_transfer import checked_cyclic_readout as checked
from wide_transfer.scope_monitor_tasks import KEEP


@dataclass(frozen=True)
class State:
    group: int | None = None
    cue: int | None = None
    phase: int | None = None
    valid: bool = True


INVALID = State(valid=False)


class Features:
    def __init__(self, fitted, commands, reference):
        self.fitted, self.reference = fitted, reference
        self.indices = {command: index for index, command in enumerate(commands)}
        self.codes = np.eye(fitted.readout.size)
        self.empty = np.zeros(fitted.readout.size)

    def word(self, observation):
        return self.fitted.readout.decode(observation)

    def start(self, word):
        # The shared terminal fit also uses an empty state to determine the feature count.
        return State(*word) if isinstance(word, tuple) else INVALID

    def advance(self, state, command, word):
        if not state.valid or word is None:
            return INVALID
        group, cue, revealed = word
        prediction = None
        if state.phase is not None:
            shift = self.fitted.changes.get((state.cue, command))
            if shift is None:
                return INVALID
            prediction = (state.phase + shift) % self.fitted.readout.size
        if revealed is not None and prediction is not None and revealed != prediction:
            return INVALID
        return State(group, cue, revealed if revealed is not None else prediction)

    def direction(self, state):
        if state.valid and state.phase is not None:
            return (state.phase + self.fitted.changes[state.cue, self.reference] - state.group) % len(self.codes)
        return None

    def features(self, state):
        direction = self.direction(state)
        return np.concatenate(([1.], self.codes[direction] if direction is not None else self.empty))


def episode_directions(features, words, pressed):
    state = features.start(features.word(words[0]))
    for index, command in enumerate(pressed):
        direction = features.direction(state)
        if direction is not None:
            yield direction
        state = features.advance(state, command, features.word(words[index + 1]))


def independently_repeated(features, episodes):
    split = len(episodes) // 2

    def covered(fold):
        evidence = Counter(direction for words, pressed, _ in fold
                           for direction in set(episode_directions(features, words, pressed)))
        return {direction for direction, resets in evidence.items() if resets >= 2}

    return frozenset(covered(episodes[:split]) & covered(episodes[split:]))


@dataclass(frozen=True)
class Candidate:
    features: Features
    weights: np.ndarray
    supported: frozenset
    commands: tuple

    def command(self, direction):
        if direction not in self.supported:
            return self.features.reference
        # Every decision feature is a common intercept plus one state indicator.
        return self.commands[int(np.argmax(self.weights[0] + self.weights[1 + direction]))]


def propose(episodes, commands, horizon, reference=KEEP):
    if reference not in commands:
        return None
    fitted = checked.identify(episodes, commands)
    if fitted is None:
        return None
    features = Features(fitted, commands, reference)
    supported = independently_repeated(features, episodes)
    if not supported:
        return None
    return Candidate(features, credit.terminal_weights(episodes, features, horizon), supported, commands)

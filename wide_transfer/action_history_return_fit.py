"""Fit the existing terminal and teacher objectives with executed-action memory."""

import numpy as np

from wide_transfer import history_return_teacher_diagnostic as teacher
from wide_transfer.scope_monitor_tasks import KEEP


model = teacher.model
LAGS, SKETCH, SCALE, SEED = 4, 32, .5, 20261220


class ActionFeatures:
    def __init__(self, public, commands):
        self.public = public
        self.labels, self.unknown = public.labels, public.unknown
        self.indices = {command: index for index, command in enumerate(commands)}
        self.missing = len(commands)
        self.actions = np.vstack((np.eye(self.missing), np.zeros(self.missing)))
        shape = len(public.codes), self.missing
        rng = np.random.default_rng(SEED)
        buckets = rng.integers(SKETCH, size=shape)
        signs = 2. * rng.integers(2, size=shape) - 1.
        self.joint = np.zeros((shape[0], shape[1] + 1, SKETCH))
        self.joint[:, :self.missing] = np.eye(SKETCH)[buckets] * signs[:, :, None]
        self.zero = np.zeros((len(model.DECAY), SKETCH))

    def word(self, observation):
        return self.public.word(observation)

    def start(self, word):
        return (word, tuple(map(tuple, self.public.zero)), (self.missing,) * LAGS,
                tuple(map(tuple, self.zero)))

    def advance(self, state, command, word):
        previous, readings, actions, joint = state
        index = self.indices.get(command, self.missing)
        readings = self.public.update(readings, previous)
        joint = model.DECAY * joint + (1. - model.DECAY) * self.joint[previous, index]
        return word, tuple(map(tuple, readings)), (index, *actions[:-1]), tuple(map(tuple, joint))

    def features(self, state):
        word, readings, actions, joint = state
        observed = self.public.features(word, readings, model.HISTORY)
        return np.concatenate((observed, SCALE * self.actions[list(actions)].ravel(), SCALE * np.ravel(joint)))


class ActionHistoryPolicy:
    guards, table = {}, {}

    def __init__(self, features, weights, commands, fallback, _mode):
        self.features, self.weights = features, weights
        self.commands, self.fallback, self.representation = commands, fallback, self

    def start(self, observation):
        return self.features.start(self.features.word(model.unwrap(observation)))

    def advance(self, state, command, observation):
        return self.features.advance(state, command, self.features.word(model.unwrap(observation)))

    def action(self, state, _remaining, abort=False):
        if abort or state[0] == self.features.unknown:
            return self.fallback
        return self.commands[int(np.argmax(self.features.features(state) @ self.weights))]


def decision_rows(observations, pressed, features):
    state = features.start(features.word(observations[0]))
    for age, command in enumerate(pressed):
        yield features.features(state), command
        if age + 1 < len(pressed):
            state = features.advance(state, command, features.word(observations[age + 1]))


def terminal_weights(episodes, features, horizon):
    count = len(features.indices)
    width = features.features(features.start(0)).size
    codes = np.eye(count) - 1. / count
    design = np.zeros((len(episodes), width, count))
    gains = np.asarray([payout for _, _, payout in episodes])
    for row, (observations, pressed, _) in enumerate(episodes):
        for context, command in decision_rows(observations, pressed, features):
            if command in features.indices:
                design[row] += np.outer(context, codes[features.indices[command]])
    matrix = design.reshape(len(episodes), -1) / horizon
    matrix -= matrix.mean(axis=0)
    gram = matrix @ matrix.T + model.PENALTY * np.eye(len(episodes))
    return (matrix.T @ np.linalg.solve(gram, gains - gains.mean())).reshape(width, count)


def teacher_weights(episodes, features, task, law, horizon):
    witness = teacher.panel.template.PublicPolicy(task, law)
    indices = features.indices
    decisions, annotated = [], []
    for observations, pressed, _ in episodes:
        memory = witness.start(observations[0])
        for age, (context, command) in enumerate(decision_rows(observations, pressed, features)):
            if command in indices:
                decisions.append(context)
                annotated.append(indices[witness.action(memory, horizon - age)])
            if age + 1 < len(pressed):
                memory = witness.advance(memory, command, observations[age + 1])
    labels = np.asarray(annotated)
    counts = np.bincount(labels, minlength=len(indices))
    frequency = np.sqrt(np.minimum(6., len(labels) / (len(indices) * counts[labels])))
    inputs = np.asarray(decisions) * frequency[:, None]
    outputs = np.eye(len(indices))[labels] * frequency[:, None]
    gram = inputs.T @ inputs + teacher.RIDGE * np.eye(inputs.shape[1])
    return np.linalg.solve(gram, inputs.T @ outputs)


def engineering():
    public = model.PublicFeatures({7: 0, 8: 1})
    features = ActionFeatures(public, (KEEP, 'move'))
    state = features.start(0)
    other = features.start(0)
    earlier = features.advance(state, KEEP, 1)
    changed = features.advance(other, 'move', 1)
    old_width = public.features(0, public.zero, model.HISTORY).size
    if (not np.array_equal(features.features(state), features.features(other))
            or not np.array_equal(features.features(earlier)[:old_width], features.features(changed)[:old_width])
            or np.array_equal(features.features(earlier)[old_width:], features.features(changed)[old_width:])):
        raise ValueError('only earlier executed commands may change the new memory features')
    fit_rows = list(decision_rows((7, 8), (KEEP, 'move'), features))
    if not np.array_equal(fit_rows[1][0], features.features(earlier)):
        raise ValueError('training and replay must use memory before the current decision')

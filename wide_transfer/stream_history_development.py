"""Separate vocabulary coverage from temporal state in public history policies."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import history_return_teacher_diagnostic as diagnostic


model, live, panel, assignment = diagnostic.model, diagnostic.live, diagnostic.panel, diagnostic.assignment
COMPACT, WIDE, STREAM = 'compact_readings', 'wide_readings', 'stream_history'
TERMINAL, TEACHER = diagnostic.ARMS
FAMILIES = tuple(name for name, law in panel.NOMINATIONS.items() if law != 'objective')
NAMESPACE = 'disclosed-stream-history-roles'
WIDE_LIMIT, MIN_CONTRAST = 128, 4
ACTION_DECAY = np.array([.4, .8, .95])[:, None]


def successor_signatures(episodes, labels, commands):
    halves = [(defaultdict(Counter), defaultdict(Counter)) for _ in range(2)]
    for index, (words, actions, _payout) in enumerate(episodes):
        by_word, by_command = halves[index % len(halves)]
        for word, command, after in zip(words[:-2], actions[:-1], words[1:-1], strict=True):
            if word in labels and command in commands:
                by_word[word][after] += 1
                by_command[word, command][after] += 1

    signatures = np.zeros((len(labels) + 1, 1 + 2 * len(commands)))
    for word, code in labels.items():
        pooled = halves[0][0][word] + halves[1][0][word]
        signatures[code, 0] = pooled[word] / max(1, pooled.total())
        for index, command in enumerate(commands):
            contrasts = []
            for by_word, by_command in halves:
                selected = by_command[word, command]
                other = by_word[word] - selected
                selected_count, other_count = selected.total(), other.total()
                if min(selected_count, other_count) < MIN_CONTRAST:
                    break
                contrasts.append({key: selected[key] / selected_count - other[key] / other_count
                                  for key in sorted(selected.keys() | other.keys())})
            if len(contrasts) == 2:
                first, second = contrasts
                product = sum(value * second.get(key, 0.) for key, value in first.items())
                signatures[code, 1 + 2 * index] = min(1., np.sqrt(max(0., product)))
                signatures[code, 2 + 2 * index] = (first.get(word, 0.) + second.get(word, 0.)) / 2.
    return signatures


class StreamHistory:
    def __init__(self, episodes, commands, horizon, mode, vocabulary=None):
        self.commands = {command: index for index, command in enumerate(commands)}
        self.mode = mode
        size = model.LIMIT if mode == COMPACT else WIDE_LIMIT
        counts = Counter(word for words, actions, _ in episodes for word in words[:len(actions)])
        selected = (word for word, _ in counts.most_common(size)) if vocabulary is None else vocabulary
        labels = {word: index for index, word in enumerate(selected)}
        self.readings = model.PublicFeatures(labels)
        self.clock = np.arange(horizon + 1) / horizon
        angles = 2. * np.pi * self.clock[:, None] * np.arange(1, 7)
        self.time = np.column_stack((self.clock, np.sin(angles), np.cos(angles)))
        self.actions = np.vstack((np.eye(len(commands)) - 1. / len(commands), np.zeros(len(commands))))
        self.empty_actions = tuple((0.,) * len(commands) for _ in ACTION_DECAY)
        if mode == STREAM:
            self.successor = successor_signatures(episodes, labels, commands)

    def start(self, observation):
        word = self.readings.word(model.unwrap(observation))
        return word, tuple(map(tuple, self.readings.zero)), 0, 0, 0, self.empty_actions

    def advance(self, state, command, observation):
        word, traces, age, dwell, prior_dwell, actions = state
        following = self.readings.word(model.unwrap(observation))
        traces = tuple(map(tuple, self.readings.update(traces, word)))
        changed = following != word
        if self.mode == STREAM:
            pressed = self.actions[self.commands.get(command, len(self.commands))]
            actions = tuple(map(tuple, ACTION_DECAY * actions + (1. - ACTION_DECAY) * pressed))
        return following, traces, age+1, 0 if changed else dwell+1, dwell+1 if changed else prior_dwell, actions

    def features(self, state):
        word, traces, age, dwell, prior_dwell, actions = state
        base = self.readings.features(word, traces, model.HISTORY)
        if self.mode != STREAM:
            return base
        waits = (1. / (1. + dwell), 1. / (1. + prior_dwell), float(dwell == 0), float(age == 0))
        return np.concatenate((base, self.time[age], waits, np.ravel(actions), self.successor[word]))


class Policy:
    guards, table = {}, {}

    def __init__(self, history, weights, commands, fallback):
        self.representation, self.weights, self.commands, self.fallback = history, weights, commands, fallback

    def action(self, state, _remaining, abort=False):
        if abort or state[0] == self.representation.readings.unknown:
            return self.fallback
        return self.commands[int(np.argmax(self.representation.features(state) @ self.weights))]


def fit_terminal(data, commands, horizon, mode, vocabulary=None, representation=StreamHistory, supported=None):
    history = representation(data, commands, horizon, mode, vocabulary)
    dimension = history.features(history.start(data[0][0][0])).size
    contrasts, features = [], []
    targets = []
    for observations, pressed, payout in data:
        current = history.start(observations[0])
        positions, encoded = [], []
        for age, command in enumerate(pressed):
            if command in history.commands and (supported is None or observations[age] in supported):
                positions.append(history.features(current))
                encoded.append(history.commands[command])
            if age + 1 < len(pressed):
                current = history.advance(current, command, observations[age+1])
        block = np.asarray(positions).reshape(-1, dimension)
        indices = np.asarray(encoded, dtype=int)
        contrasts.append((block.T @ history.actions[indices] / horizon).ravel())
        features.append(block)
        targets.append(payout)

    matrix = np.asarray(contrasts)
    matrix -= matrix.mean(axis=0)
    payouts = np.asarray(targets)
    weights = matrix.T @ np.linalg.solve(matrix @ matrix.T + diagnostic.RIDGE * np.eye(len(data)),
                                        payouts - payouts.mean())
    return history, weights.reshape(-1, len(commands)), features


def fit(data, commands, task, law, horizon, mode, vocabulary=None, representation=StreamHistory):
    history, terminal, features = fit_terminal(data, commands, horizon, mode, vocabulary, representation)
    witness = panel.template.PublicPolicy(task, law)
    labels = []
    for observations, pressed, _ in data:
        memory = witness.start(observations[0])
        for age, command in enumerate(pressed):
            if command in history.commands:
                labels.append(history.commands[witness.action(memory, horizon-age)])
            if age + 1 < len(pressed):
                memory = witness.advance(memory, command, observations[age+1])
    width = len(commands)
    actions = np.asarray(labels)
    counts = np.bincount(actions, minlength=width)
    frequency = np.sqrt(np.minimum(6., len(actions) / (width * counts[actions])))
    training = np.vstack(features) * frequency[:, None]
    answers = np.eye(width)[actions] * frequency[:, None]
    gram = training.T @ training + diagnostic.RIDGE * np.eye(training.shape[1])
    teacher = np.linalg.solve(gram, training.T @ answers)
    return history, (terminal, teacher)


def collection(identity, namespace, *, design=panel):
    family, law, draw = identity
    seed = f'{namespace}:{family}:{draw}'
    scout, commands, first_charge, invalid = model.feedback.gather(design, family, law, f'{seed}:scout', live.SCOUT,
        lambda moves, fallback: model.feedback.Uniform(moves, fallback, f'{seed}:random-scout'))
    episodes, more_commands, charge, failed = model.feedback.gather(design, family, law, f'{seed}:collection',
        max(diagnostic.BUDGETS) - live.SCOUT,
        lambda moves, fallback: assignment.Repeated(moves, fallback, f'{seed}:repeated'))
    if invalid or failed or commands != more_commands or len(scout + episodes) != max(diagnostic.BUDGETS):
        raise ValueError('require complete common protected training data')
    return seed, scout + episodes, commands, first_charge + charge


def evaluate(identity):
    family, law, draw = identity
    seed, episodes, commands, charge = collection(identity, NAMESPACE)
    horizon = panel.FAMILIES[family].horizon
    full_length = max(len(actions) for _, actions, _ in episodes)
    rows = []
    for budget, mode in product(diagnostic.BUDGETS, (COMPACT, WIDE, STREAM)):
        data = episodes[:budget]
        fitted, coefficients = fit(data, commands, panel.TASKS[family], law, horizon, mode)
        for evidence, weights in zip((TERMINAL, TEACHER), coefficients, strict=True):
            def candidate(_, fallback):
                return Policy(fitted, weights, commands, fallback)

            tested, _, spent, scope = model.feedback.gather(panel, family, law, f'{seed}:assessment', model.ASSESS,
                                                            candidate)
            rows.append(dict(family=family, law=law, draw=draw, evidence=evidence, representation=mode,
                             fit_resets=budget, fit_charge=sum(len(actions) + 1 for _, actions, _ in data),
                             source_charge=charge, assessment_charge=spent,
                             assessed=len(tested), scope=scope, vocabulary=len(fitted.readings.labels),
                             early_retreat=sum(len(actions) < full_length for _, actions, _ in tested),
                             gain=mean(payout for _, _, payout in tested) if len(tested) == model.ASSESS else None))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--workers', type=int, default=3)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = ((family, law, draw) for family in FAMILIES for law in ('stationary', panel.NOMINATIONS[family])
              for draw in range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        write_csv(args.output, [row for group in workers.map(evaluate, roster) for row in group])

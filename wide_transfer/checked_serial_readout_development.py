"""Infer a periodic censored readout and fit action directions from terminal returns."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_representation_development as evidence
from wide_transfer import live_inventory_scope_transfer_external as panel
from wide_transfer.public_cue_transfer_external_panel import unwrap
from wide_transfer.scope_monitor_tasks import KEEP


CASES = tuple((panel.tasks.CORRELATION, law) for law in panel.REGIMES) + (
    (panel.tasks.PULL_IN, 'dynamics'), (panel.tasks.CASTING, 'objective'), (panel.tasks.NATIVE, 'actions'),
)
ARMS = 'constant', 'last_report', 'even_gap', 'odd_gap'
CHECKED = 'validated_choice'
RESERVED, DRAWS = 2323299, range(2323300, 2323308)
DISCOVER, CHECK, FIT, VALIDATE, ASSESS = 16, 16, 48, 16, 24
WIDTH, MIN_COMMAND_OBSERVATIONS, MIN_PROBE_ADVANTAGE = 3, 16, .30
MIN_RETURN_SKILL = .10


@dataclass(frozen=True)
class Readout:
    reset: int
    period: int
    decisions: frozenset
    absent: int
    signals: tuple
    after: frozenset
    probe: int


def batches(data, reset):
    episodes = []
    for words, actions, payout in data:
        starts = [index for index, word in enumerate(words[:len(actions)]) if word == reset]
        if not starts or starts[0] != 0 or len(starts) < 3:
            return ()
        episodes.append(([(words[left:right], actions[left:right]) for left, right in zip(starts, starts[1:])], payout))
    return episodes


def exposure(episodes, decisions, signals, commands):
    observed, produced = Counter(), Counter()
    for lots, _ in episodes:
        for words, actions in lots:
            for age, word in enumerate(words):
                if word in decisions:
                    break
                if age >= 1 and actions[age - 1] in commands:
                    action = actions[age - 1]
                    observed[action] += 1
                    produced[action] += word in signals
    return {action: produced[action] / observed[action] for action in commands
            if observed[action] >= MIN_COMMAND_OBSERVATIONS}


def probe_advantage(rates, command, commands):
    if set(rates) != set(commands):
        return 0.
    return rates[command] - max(rates[action] for action in commands if action != command)


def infer(data, commands):
    initial = {words[0] for words, _, _ in data}
    if len(initial) != 1 or len(commands) < 2 or KEEP not in commands:
        return None
    reset, = initial
    episodes = batches(data, reset)
    periods = {len(words) for lots, _ in episodes for words, _ in lots}
    if len(periods) != 1:
        return None
    period, = periods
    if not 6 <= period <= 64:
        return None
    histograms = [Counter(words[1:]) for lots, _ in episodes for words, _ in lots]
    seen = set().union(*histograms)
    decisions = frozenset(word for word in seen if all(histogram[word] <= 1 for histogram in histograms))
    if not decisions or any(sum(histogram[word] for word in decisions) != 1 for histogram in histograms):
        return None
    before, after = Counter(), set()
    for lots, _ in episodes:
        for words, _ in lots:
            time = next(index for index, word in enumerate(words) if word in decisions)
            before.update(words[1:time])
            after.update(words[time + 1:])
    if len(before) != 3 or not after or after.intersection(before):
        return None
    absent, _ = before.most_common(1)[0]
    signals = tuple(sorted(set(before) - {absent}))
    rates = exposure(episodes, decisions, signals, commands)
    if len(rates) != len(commands):
        return None
    probe = max(commands, key=rates.__getitem__)
    if probe_advantage(rates, probe, commands) < MIN_PROBE_ADVANTAGE:
        return None
    return Readout(reset, period, decisions, absent, signals, frozenset(after), probe)


def allowed_lot(words, readout):
    landmarks = [index for index, word in enumerate(words) if word in readout.decisions]
    if len(words) != readout.period or len(landmarks) != 1:
        return False
    time, = landmarks
    return (set(words[1:time]) <= {readout.absent, *readout.signals}
            and set(words[time + 1:]) <= readout.after)


def checked_layout(episodes, readout, commands):
    if not episodes or any(not allowed_lot(words, readout) for lots, _ in episodes for words, _ in lots):
        return 0.
    return probe_advantage(exposure(episodes, readout.decisions, readout.signals, commands), readout.probe, commands)


def initial(word):
    return word, 0, None, 0, 0, 0


def update(state, word, readout):
    _, time, last, last_time, even, odd = state
    if word == readout.reset:
        return initial(word)
    time += 1
    if word in readout.signals:
        if last is not None:
            direction = 1 if last == word else -1
            if (time - last_time) % 2:
                odd += direction
            else:
                even += direction
        last, last_time = word, time
    return word, time, last, last_time, even, odd


def context(state, readout, arm):
    _, _, last, _, even, odd = state
    if arm == 'odd_gap':
        return 1 + (odd > 0) - (odd < 0)
    if arm == 'even_gap':
        return 1 + (even > 0) - (even < 0)
    if arm == 'last_report' and last in readout.signals:
        return 2 * readout.signals.index(last)
    return 1


def design(episodes, readout, commands, arm):
    indices = {command: index for index, command in enumerate(commands)}
    matrix = np.zeros((len(episodes), WIDTH, len(commands)))
    values = np.asarray([payout for _, payout in episodes])
    for index, (lots, _) in enumerate(episodes):
        for words, actions in lots:
            state = initial(words[0])
            for word, action in zip(words[1:], actions[1:], strict=True):
                state = update(state, word, readout)
                if word in readout.decisions:
                    if action in indices:
                        matrix[index, context(state, readout, arm), indices[action]] += 1. / len(lots)
                    break
    return matrix, values


def fit(episodes, readout, commands, arm):
    matrix, values = design(episodes, readout, commands, arm)
    observations = matrix.sum(axis=(0, 2))
    matrix = matrix.reshape(len(episodes), WIDTH * len(commands))
    center = matrix.mean(axis=0)
    matrix -= center
    cross = matrix.T @ matrix + .015 * np.eye(matrix.shape[1])
    weights = np.linalg.solve(cross, matrix.T @ (values - values.mean()))
    labels = tuple(commands[index] for index in weights.reshape(WIDTH, len(commands)).argmax(axis=1))
    return labels, observations, weights, values.mean() - center @ weights


def validation_loss(episodes, readout, commands, arm, model):
    _, _, weights, intercept = model
    matrix, values = design(episodes, readout, commands, arm)
    errors = intercept + matrix.reshape(len(episodes), len(weights)) @ weights - values
    return float(np.mean(errors ** 2))


class Actor:
    guards, table = {}, {}

    def __init__(self, readout, fallback, arm, labels):
        self.readout, self.fallback, self.arm, self.labels = readout, fallback, arm, labels
        self.representation = self

    def start(self, word):
        return initial(unwrap(word))

    def advance(self, state, _action, observation):
        return update(state, unwrap(observation), self.readout)

    def action(self, state, _remaining, abort=False):
        word, time, *_ = state
        if abort:
            return self.fallback
        if word in self.readout.decisions:
            return self.labels[context(state, self.readout, self.arm)]
        if time < self.readout.period and word in (self.readout.reset, self.readout.absent, *self.readout.signals):
            return self.readout.probe
        return KEEP


def measure(identity):
    (family, law), draw = identity
    seed = f'disclosed-checked-serial-readout:{family}:{law}:{draw}'
    needed = DISCOVER + CHECK + FIT + VALIDATE
    data, commands, cost, failed = evidence.gather(
        panel, family, law, f'{seed}:fit', needed,
        lambda available, fallback: evidence.Uniform(available, fallback, f'{seed}:uniform'),
    )
    if failed or len(data) != needed:
        raise ValueError('the shared protected fit must complete in scope')
    found = infer(data[:DISCOVER], commands)
    check = batches(data[DISCOVER:DISCOVER + CHECK], found.reset) if found else ()
    advantage = checked_layout(check, found, commands) if found else 0.
    terminal = validation = ()
    if found and advantage >= MIN_PROBE_ADVANTAGE:
        terminal = batches(data[-FIT - VALIDATE:-VALIDATE], found.reset)
        validation = batches(data[-VALIDATE:], found.reset)
        if min(checked_layout(fold, found, commands) for fold in (terminal, validation)) < MIN_PROBE_ADVANTAGE:
            terminal = ()
    base = dict(family=family, law=law, draw=draw, layout=found is not None, checked=bool(terminal),
                period=found.period if found else None, checked_probe_lift=advantage, fit_charge=cost,
                fit_gain=mean(row[-1] for row in data))
    if not terminal:
        return [dict(base, arm=arm, gain=0., assessed=0) for arm in (*ARMS, CHECKED)]
    rows = []
    models = {arm: fit(terminal, found, commands, arm) for arm in ARMS}
    losses = {arm: validation_loss(validation, found, commands, arm, models[arm]) for arm in ARMS}
    for arm in ARMS:
        labels, counts, _, _ = models[arm]
        first, first_counts, _, _ = fit(terminal[:FIT // 2], found, commands, arm)
        second, second_counts, _, _ = fit(terminal[FIT // 2:], found, commands, arm)
        agreement = sum(first[index] == second[index] == labels[index]
                        for index in (0, 2) if min(first_counts[index], second_counts[index]) >= 1.)
        rows.append(dict(base, arm=arm, label_low=labels[0], label_neutral=labels[1], label_high=labels[2],
                         fold_agreement=agreement, fit_low=counts[0], fit_high=counts[2], validation_loss=losses[arm],
                         validation_skill=1. - losses[arm] / max(losses['constant'], 1.e-12)))
    eligible = [row for row in rows if row['arm'] != 'constant' and row['label_low'] != row['label_high']
                and row['fold_agreement'] == 2 and row['validation_skill'] >= MIN_RETURN_SKILL]
    selected = max(eligible, key=lambda row: row['validation_skill']) if eligible else None
    for row in rows:
        arm = row['arm']
        labels = models[arm][0]
        tested, _, charge, bad_scope = evidence.gather(
            panel, family, law, f'{seed}:assessment', ASSESS,
            lambda _, fallback: Actor(found, fallback, arm, labels),
        )
        if bad_scope or len(tested) != ASSESS:
            raise ValueError('independent assessment must finish inside the protected floor')
        row.update(gain=mean(result[-1] for result in tested), assessed=len(tested), assessment_charge=charge)
    choices = dict(selected, arm=CHECKED, source_arm=selected['arm']) if selected else dict(base, arm=CHECKED,
                                                                                         gain=0., assessed=0)
    rows.append(choices)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        write_csv(args.output, [row for rows in executor.map(measure, product(CASES, draws)) for row in rows])

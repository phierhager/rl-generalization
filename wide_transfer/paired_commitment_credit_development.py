"""Compare marginal and joint terminal credit for two public decisions with feedback."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import checked_serial_readout_development as source
from wide_transfer import live_inventory_scope_transfer_external as disclosed
from wide_transfer.scope_monitor_tasks import KEEP


ARMS = 'current_marker', 'additive_history', 'joint_commitment'
CASES = tuple((disclosed.tasks.NATIVE, law) for law in disclosed.REGIMES) + (
    (disclosed.tasks.CORRELATION, 'observation'), (disclosed.tasks.CASTING, 'objective'),
)
RESERVED, DRAWS = 2324699, range(2324700, 2324712)
SHAPE, CHECK, FIT, ASSESS = 12, 12, 48, 24


@dataclass(frozen=True)
class Pattern:
    cues: frozenset
    events: frozenset
    filler: frozenset
    period: int


def blocks(words, actions, cues):
    offsets = [index for index, word in enumerate(words[:len(actions)]) if word in cues]
    if not offsets or offsets[0] != 0:
        return ()
    return [(words[left:right], actions[left:right]) for left, right in zip(offsets, offsets[1:])]


def infer(data):
    cues = frozenset(words[0] for words, _, _ in data)
    if not 2 <= len(cues) <= 16:
        return None
    observed = [block for words, actions, _ in data for block in blocks(words, actions, cues)]
    if len(observed) < 4 * len(data):
        return None
    periods = {len(actions) for _, actions in observed}
    if len(periods) != 1:
        return None
    period, = periods
    if not 4 <= period <= 32:
        return None
    spectra = [Counter(words[1:]) for words, _ in observed]
    seen = set().union(*spectra)
    events = frozenset(word for word in seen if all(count[word] <= 1 for count in spectra))
    if not events or any(sum(count[word] for word in events) != 1 for count in spectra):
        return None
    return Pattern(cues, events, frozenset(seen - events), period)


def decisions(episode, pattern):
    words, actions, _ = episode
    items = []
    for tape, commands in blocks(words, actions, pattern.cues):
        final = [position for position, word in enumerate(tape) if word in pattern.events]
        if (len(tape) != pattern.period or len(final) != 1
                or any(word not in pattern.filler | pattern.events for word in tape[1:])):
            return ()
        position, = final
        items.append((tape[0], commands[0], commands[position]))
    return items


def fit(observations, commands, pattern, arm, *, local_support=False):
    options = tuple(product(sorted(pattern.cues), commands, commands))
    keys = {option: index for index, option in enumerate(options)}
    observed = Counter()
    returns = np.zeros(len(observations))
    matrix = np.zeros((len(observations), len(options)))
    for index, (samples, gain) in enumerate(observations):
        returns[index] = gain
        for sample in samples:
            matrix[index, keys[sample]] += 1. / len(samples)
            observed[sample] += 1
    supported = {option for option in options if observed[option] >= 4}
    if not local_support and len(supported) != len(options):
        return None

    # A feature for each pair is the only additional term in the complete joint comparison.
    if arm == 'joint_commitment':
        features = np.eye(len(options))
    else:
        contexts = {cue: index for index, cue in enumerate(sorted(pattern.cues))}
        actions = {action: index for index, action in enumerate(commands)}
        width = len(contexts) * len(actions)
        second_width = width if arm == 'additive_history' else len(actions)
        features = np.zeros((len(options), width + second_width))
        for index, (cue, first, second) in enumerate(options):
            features[index, contexts[cue] * len(actions) + actions[first]] = 1.
            second_slot = contexts[cue] * len(actions) if arm == 'additive_history' else 0
            features[index, width + second_slot + actions[second]] = 1.
    predictors = matrix @ features
    predictors -= predictors.mean(axis=0)
    covariance = predictors.T @ predictors + .015 * np.eye(predictors.shape[1])
    coefficients = np.linalg.solve(covariance, predictors.T @ (returns - returns.mean()))
    predicted = dict(zip(options, features @ coefficients, strict=True))
    chosen = {}
    for cue in sorted(pattern.cues):
        choices = [pair for pair in product(commands, commands) if (cue, *pair) in supported]
        if choices:
            chosen[cue] = max(choices, key=lambda pair: predicted[(cue, *pair)])
    return chosen or None


class Program:
    guards, table = {}, {}

    def __init__(self, pattern, choices, fallback):
        self.pattern, self.choices, self.fallback = pattern, choices, fallback
        self.representation = self

    def start(self, observation):
        word = source.unwrap(observation)
        return word, word

    def advance(self, memory, _command, observation):
        word = source.unwrap(observation)
        cue = word if word in self.pattern.cues else memory[1]
        return word, cue

    def action(self, state, _remaining, abort=False):
        word, cue = state
        if abort:
            return self.fallback
        if cue not in self.choices:
            return KEEP
        program = self.choices[cue]
        if word in self.pattern.cues:
            return program[0]
        if word in self.pattern.events:
            return program[1]
        return KEEP


def measure(identity):
    (family, law), draw = identity
    seed = f'disclosed-paired-commitment-credit:{family}:{law}:{draw}'
    data, commands, charged, failure = source.evidence.gather(
        disclosed, family, law, f'{seed}:fit', SHAPE + CHECK + FIT,
        lambda options, fallback: source.evidence.Uniform(options, fallback, f'{seed}:exploration'))
    if failure or len(data) != SHAPE + CHECK + FIT:
        raise ValueError('use complete clean randomized logs under the declared scope')
    pattern = infer(data[:SHAPE])
    base = dict(family=family, law=law, draw=draw, structure=pattern is not None, fit_charge=charged)
    if pattern is None or any(not decisions(row, pattern) for row in data[SHAPE:]):
        return [dict(base, arm=arm, release=False, gain=0.) for arm in ARMS]
    history = [(decisions(row, pattern), row[-1]) for row in data[-FIT:]]
    outcomes = []
    for arm in ARMS:
        choices = fit(history, commands, pattern, arm)
        if choices is None:
            outcomes.append(dict(base, arm=arm, release=False, gain=0.))
            continue
        rows, _, cost, bad = source.evidence.gather(disclosed, family, law, f'{seed}:assessment', ASSESS,
                                             lambda _, fallback: Program(pattern, choices, fallback))
        if bad or len(rows) != ASSESS:
            raise ValueError('each fitted policy needs a complete independent protected assessment')
        outcomes.append(dict(base, arm=arm, release=True, gain=mean(row[-1] for row in rows), assessment_charge=cost,
                             bindings=len(choices), period=pattern.period))
    return outcomes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    draws = (RESERVED,) if args.smoke else DRAWS
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        write_csv(args.output, [row for group in executor.map(measure, product(CASES, draws)) for row in group])

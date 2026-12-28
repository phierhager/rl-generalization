"""Collect complete returns to reduce uncertainty in local action comparisons."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path
from random import Random
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_goal_trials_development as direct
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.interventional_motion import Uniform
from wide_transfer.panel import REGIMES


feedback, live, graph = direct.feedback, direct.live, direct.graph
SHORT, LONG = 20, 32
ARMS = 'short_uniform', 'short_contrast_directed', 'long_uniform'


class ReturnDesign:
    def __init__(self, commands, dynamics):
        self.commands, self.dynamics = commands, dynamics
        self.words = tuple(sorted({word for word, _ in dynamics} | set(dynamics.values())))
        actions = {command: index for index, command in enumerate(commands)}
        words = {word: index for index, word in enumerate(self.words)}
        a, w = len(actions), len(words)
        self.terms = {}
        for word, command in product(self.words, commands):
            successor = dynamics.get((word, command), word)
            self.terms[word, command] = [1 + actions[command], 1 + a + words[successor],
                                         1 + a + w + words[word] * a + actions[command]]
        self.size = 1 + a + w + w * a
        basis = np.eye(self.size)
        local = np.array([[basis[self.terms[word, command]].sum(axis=0) for command in commands]
                          for word in self.words])
        self.contrasts = (local - local.mean(axis=1, keepdims=True)).reshape(-1, self.size)
        self.covariance = np.eye(self.size) / .005

    def observed(self, words, commands, delay):
        feature = np.zeros(self.size)
        feature[0] = 1.
        for age, command in enumerate(commands):
            state = feedback.current_state(words[age], commands[max(0, age - delay):age], self.dynamics)
            terms = self.terms.get((state, command))
            if terms is not None:
                feature[terms] += 1. / len(commands)
        return feature

    def record(self, words, commands, delay):
        observed = self.observed(words, commands, delay)
        projected = self.covariance @ observed
        self.covariance -= np.outer(projected, projected) / (1. + observed @ projected)

    def variance(self):
        return float(np.sum((self.contrasts @ self.covariance) * self.contrasts))

    def forecast(self, policy, length):
        predicted = []
        for start in self.words:
            state, feature = start, np.zeros(self.size)
            feature[0] = 1.
            for _ in range(length):
                command = policy[state]
                feature[self.terms[state, command]] += 1. / length
                state = self.dynamics.get((state, command), state)
            predicted.append(feature)
        return np.array(predicted)

    def information(self, forecasts):
        projected = forecasts @ self.covariance
        reduction = np.sum((projected @ self.contrasts.T) ** 2, axis=-1)
        return np.mean(reduction / (1. + np.sum(projected * forecasts, axis=-1)), axis=-1)


def policy_bank(design, seed):
    commands = design.commands
    random = Random(f'{seed}:contrast-policy-bank')
    policies = {tuple((word, command) for word in design.words) for command in commands}
    for _ in range(24):
        policies.add(tuple((word, random.choice(commands)) for word in design.words))
    groups = direct.policy_options(design.dynamics, commands)
    for proposal in islice(product(*groups), 24):
        table = dict(entry for group in proposal for entry in group)
        policies.add(tuple((word, table[word] if word in table else random.choice(commands))
                           for word in design.words))
    return tuple(map(dict, sorted(policies)))


def fit(trials, reference, commands, seed, arm, *, extend_below=None, reserve=0):
    model = direct.identify(trials, reference, commands, seed)
    if model is None:
        return (), False, 1.
    delay, transitions = model
    spec = ReturnDesign(commands, transitions)
    initial = spec.variance()
    trained = []
    uniform = DeadlineController(Uniform(commands, reference.fallback, f'{seed}:uniform-returns'))
    policies = policy_bank(spec, seed) if arm == ARMS[1] else ()
    forecasts = np.array([spec.forecast(policy, trials.span - 1) for policy in policies])
    model_counts = {key: Counter({following: 1}) for key, following in transitions.items()}
    first = LONG if arm == ARMS[-1] else SHORT
    checkpoints = (first, LONG) if extend_below is not None and first < LONG else (first,)
    width = 1. - trials.floor
    best, best_gain = (), live.slot.MIN_GAIN * width
    for target in checkpoints:
        remaining = target - len(trained)
        if trials.available() < remaining + graph.SCREEN + reserve:
            break
        for index in range(len(trained), target):
            actor = uniform
            if policies and index % 4:
                winner = int(np.argmax(spec.information(forecasts)))
                actor = DeadlineController(feedback.Actor(reference.fallback, delay, policies[winner], transitions))
            measured = trials.sample(actor, 'protected_directional_reward_fit')
            if measured is None:
                return (), True, spec.variance() / initial
            episode, raw = measured
            words, pressed = feedback.evidence.words_and_commands(episode, include_terminal=True)
            trained.append((words, pressed, raw - trials.floor))
            spec.record(words, pressed, delay)
        policy, _ = feedback.make_policy(spec.words, commands, model_counts, trained, delay)
        actor = DeadlineController(feedback.Actor(reference.fallback, delay, policy, transitions))
        evaluated = trials.gather(actor, graph.SCREEN, 'fresh_directional_return_check')
        if len(evaluated) != graph.SCREEN:
            return (), True, spec.variance() / initial
        gain = mean(raw for _, raw in evaluated) - trials.floor
        if gain >= best_gain:
            best, best_gain = (delay, policy, transitions), gain
        if extend_below is not None and best_gain >= extend_below * width:
            break
    return best, True, spec.variance() / initial


def proposals(design, family, law, seed, arm):
    world = design.Episodes(family, law, 0, seed)
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        budget = (direct.PROBES + LONG + graph.SCREEN) * (world.interface.horizon + 1)
        trials = feedback.evidence.Trials(world, capability, budget, world.baseline, lambda _: world.raw)
        with patch.object(world, 'discovery_scope', True):
            candidate, identified, ratio = fit(trials, reference, commands, seed, arm)
        return candidate, world.spent, identified, ratio, not trials.clean
    finally:
        world.close()


def compare(case):
    family, law, draw, quiet = case
    variants = direct.excitation
    design = (SimpleNamespace(**dict(vars(variants.disclosed), Episodes=variants.QuietEpisodes))
              if quiet else feedback.PANELS[family])
    seed = f'disclosed-prespecified-action-contrasts:{family}:{draw}'
    rows = []
    for arm in ARMS:
        candidate, charge, identified, ratio, scope = proposals(design, family, law, seed, arm)
        gain, assessment_scope = 0., False
        if candidate:
            delay, policy, dynamics = candidate

            def install(_commands, fallback):
                return feedback.Actor(fallback, delay, policy, dynamics)

            evaluated, _, _, assessment_scope = feedback.gather(
                design, family, law, f'{seed}:assessment', feedback.ASSESS, install)
            if len(evaluated) == feedback.ASSESS:
                gain = mean(value for _, _, value in evaluated)
        rows.append(dict(family=family, law=law, draw=draw, quiet=quiet, arm=arm, gain=gain, charge=charge,
                         contrast_ratio=ratio, model=identified, nominated=bool(candidate),
                         scope_failure=scope or assessment_scope))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = ((family, law, draw, quiet) for (family, quiet), law, draw in
             product((*((name, False) for name in feedback.PANELS), (direct.excitation.storage, True)), REGIMES,
                     range(args.first_draw, args.first_draw + args.draws)))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])

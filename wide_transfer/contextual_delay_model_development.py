"""Validate changes in actuation lag that depend on a public reset context."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import delayed_feedback_excitation_development as excitation
from wide_transfer import delayed_reward_contrast_development as reward
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


feedback, live = excitation.feedback, excitation.live
FAMILY = excitation.storage
FIT, SELECT, CHECK = 48, 12, 12
ARMS = 'no_delay', 'global_delay', 'checked_context_delay'
TYPES = 'fixed_delay', 'public_context', 'hidden_delay'


class ContextLag(excitation.QuietLaggedBalance):
    """Make the latency depend on the target emitted by every public reading."""

    lags = 1, 2, 4

    def lag(self, recoded):
        choices = self.lags[::-1] if recoded else self.lags
        return choices[self.targets[self.age]]

    def observe(self, regime, active):
        recoded = regime == 'observation' and active
        measured = (self.states[max(0, self.age - self.lag(recoded))] + self.sensor[self.age]) % 3
        if recoded:
            measured = 2 - measured
        return self.coded(3 * self.targets[self.age] + measured, regime, active)


class HiddenLag(ContextLag):
    def initialize(self):
        super().initialize()
        self.hidden = tuple(self.rng.choice(self.lags) for _ in range(self.horizon + 1))

    def lag(self, recoded):
        return self.hidden[self.age]


def make_design(cohort, variant=None):
    if variant is None:
        variant = dict(zip(TYPES, (excitation.QuietLaggedBalance, ContextLag, HiddenLag), strict=True))[cohort]
    disclosed = excitation.disclosed

    class Episodes(disclosed.Episodes):
        def __init__(self, family, law, switch, seed):
            with patch.dict(disclosed.TASKS, {FAMILY: variant}):
                super().__init__(family, law, switch, seed)

    return SimpleNamespace(**dict(vars(disclosed), Episodes=Episodes))


def groups(rows, model, vocabulary):
    separated = defaultdict(list)
    for row in rows:
        separated[row[0]].append(row)
    return {word: feedback.predict_score(items, model, vocabulary) for word, items in separated.items() if len(items) >= 24}


def score(data, tables, delays, vocabulary):
    # All lag candidates evaluate exactly the same readouts and times.
    candidates = [list(feedback.transition_rows(data, lag)) for lag in feedback.DELAYS]
    combined = (choices[delays.get(choices[0][0], 0)] for choices in zip(*candidates, strict=True))
    return feedback.predict_score(combined, tables, vocabulary)


def composed(tables, mapping):
    return {key: counts for lag, table in enumerate(tables) for key, counts in table.items()
            if mapping.get(key[0], 0) == lag}


def select(learning, choosing, verifying):
    words = tuple(sorted({word for path, _, _ in learning for word in path}))
    supported_readout = {word for path, _, _ in verifying for word in path} <= set(words)
    tables = [feedback.transition_map(feedback.transition_rows(learning, lag), 8) for lag in feedback.DELAYS]
    rows = [list(feedback.transition_rows(choosing, lag)) for lag in feedback.DELAYS]
    selected = [feedback.predict_score(samples, table, len(words)) for samples, table in zip(rows, tables, strict=True)]
    best = max(feedback.DELAYS, key=selected.__getitem__)
    uniform = dict.fromkeys(words, best)
    constant = [feedback.predict_score(feedback.transition_rows(verifying, lag), table, len(words))
                for lag, table in zip(feedback.DELAYS, tables, strict=True)]
    alternative = max(constant[lag][0] for lag in feedback.DELAYS if lag != best)
    supported = bool(supported_readout and best and constant[best][0] - alternative >= live.MIN_PREDICTION_ADVANTAGE
                     and constant[best][1] >= live.MIN_MODAL_ACCURACY)
    local = [groups(sample, table, len(words)) for sample, table in zip(rows, tables, strict=True)]
    adapted = dict(uniform)
    for word in words:
        if any(word not in estimate for estimate in local):
            continue
        first, second = sorted(feedback.DELAYS, key=lambda lag: local[lag][word], reverse=True)[:2]
        if local[first][word][0] - local[second][word][0] >= .05 and local[first][word][1] >= .60:
            adapted[word] = first
    table = composed(tables, adapted)
    verified = score(verifying, table, adapted, len(words))
    global_max = max(value[0] for value in constant)
    local_pass = (supported_readout and len(set(adapted.values())) > 1
                  and verified[0] - global_max >= .05 and verified[1] >= .60)
    zero = dict.fromkeys(words, 0)
    return ((zero, tables[0], constant[0], True),
            (uniform, tables[best], constant[best], supported),
            (adapted, table, verified, local_pass))


class Actor(feedback.Actor):
    def __init__(self, fallback, delays, policy, transitions):
        super().__init__(fallback, max(delays.values()), policy, transitions)
        self.delays = delays

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        word, recent = state
        delay = self.delays.get(word, 0)
        inferred = feedback.current_state(word, recent[-delay:] if delay else (), self.transitions)
        return self.policy.get(inferred, KEEP)


class ContextDesign(reward.ReturnDesign):
    def observed(self, words, pressed, delays):
        features = np.zeros(self.size)
        features[0] = 1.
        for age, command in enumerate(pressed):
            delay = delays.get(words[age], 0)
            state = feedback.current_state(words[age], pressed[max(0, age - delay):age], self.dynamics)
            terms = self.terms.get((state, command))
            if terms is not None:
                features[terms] += 1. / len(pressed)
        return features


def reward_policy(commands, delays, table, episodes):
    modal = {key: feedback.modal(counts) for key, counts in table.items()}
    spec = ContextDesign(commands, modal)
    values = np.array([spec.observed(words, pressed, delays) for words, pressed, _ in episodes])
    ridge = .005 * np.eye(spec.size)
    ridge[0, 0] = 0.
    fitted = np.linalg.solve(values.T @ values + ridge, values.T @ np.array([gain for _, _, gain in episodes]))
    choices = {word: max(commands, key=lambda action: sum(fitted[spec.terms[word, action]])) for word in spec.words}
    return choices, modal


def compare(identity, *, counts=(FIT, SELECT, CHECK), design=None):
    cohort, law, draw = identity
    seed = f'disclosed-contextual-latency:{cohort}:{draw}'
    if design is None:
        design = make_design(cohort)
    fitting, selecting, checking = counts
    selected_at = fitting + selecting
    episodes, commands, charge, scope = feedback.gather(
        design, FAMILY, law, f'{seed}:fitting', selected_at + checking,
        lambda available, fallback: feedback.Uniform(available, fallback, seed))
    if len(episodes) != selected_at + checking:
        raise ValueError('protect all model development samples')
    learned = episodes[:fitting]
    compared = select(learned, episodes[fitting:selected_at], episodes[selected_at:])
    rows = []
    for arm, (delays, table, validation, supported) in zip(ARMS, compared, strict=True):
        gain, assess_scope = 0., False
        if supported:
            policy, dynamics = reward_policy(commands, delays, table, learned)
            tested, _, _, assess_scope = feedback.gather(
                design, FAMILY, law, f'{seed}:assessment', feedback.ASSESS,
                lambda _commands, fallback: Actor(fallback, delays, policy, dynamics))
            if len(tested) == feedback.ASSESS:
                gain = mean(value for _, _, value in tested)
        rows.append(dict(cohort=cohort, law=law, draw=draw, arm=arm, charge=charge, gain=gain,
                         modal_accuracy=validation[1], log_score=validation[0], supported=supported,
                         delays='/'.join(map(str, sorted(set(delays.values())))), scope_failure=scope or assess_scope))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=12)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--episodes', type=int, nargs=3, default=(FIT, SELECT, CHECK),
                     metavar=('FIT', 'SELECT', 'CHECK'))
    args = cli.parse_args()
    if min(args.episodes) < 1:
        cli.error('use independent fitting, selection and validation episode sets')
    cases = product(TYPES, REGIMES, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        check = partial(compare, counts=args.episodes)
        write_csv(args.output, [row for group in pool.map(check, cases) for row in group])

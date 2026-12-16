"""Compare sparse and dense randomized edits for locating terminal decision effects."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import action_time_contrast_development as timing
from wide_transfer import learned_decision_time_development as fitted


NAMESPACE = 'disclosed-sparse-terminal-time'
FOLD_SIZE = 12
DENSITIES = dict(sparse_terminal_return=2, dense_terminal_return=6)


class SelectedCommands(timing.Intervention):
    def __init__(self, actor, commands, positions):
        super().__init__(actor, 0, 0, commands)
        self.positions = positions

    def action(self, state, remaining, abort=False):
        age, context = state
        wanted = self.actor.action(context, remaining, abort)
        if abort or age not in self.positions:
            return wanted
        if wanted in self.commands:
            return self.commands[(self.commands.index(wanted) + 1) % len(self.commands)]
        return self.commands[0]


def assignments(seed, points, count):
    random = Random(seed)
    chosen = np.zeros((2, FOLD_SIZE, points), dtype=bool)
    for fold, position in product(range(2), range(points)):
        chosen[fold, random.sample(range(FOLD_SIZE), count), position] = True
    return chosen


def terminal_ranks(run, seed, commands, baseline, points, count):
    planned = assignments(seed, points, count)
    payoffs = np.empty((2, FOLD_SIZE))
    charged = 0
    for fold, repeat in product(range(2), range(FOLD_SIZE)):
        positions = frozenset(np.flatnonzero(planned[fold, repeat]))
        response = partial(SelectedCommands, commands=commands, positions=positions)
        records, _, charge, _ = run(f'{seed}:train:{fold}:{repeat}', 1, response)
        payoffs[fold, repeat] = baseline[fold, repeat] - records[0][1]
        charged += charge
    selected = (planned * payoffs[:, :, None]).sum(axis=1) / count
    reference = ((~planned) * payoffs[:, :, None]).sum(axis=1) / (FOLD_SIZE - count)
    effects = selected - reference
    score = effects[0] * effects[1]
    return score, charged, float(np.mean(payoffs)), float(np.mean(np.abs(payoffs) >= .05 - 1e-12))


def compare(identity):
    family, law, draw = identity
    design = fitted.PANELS[family]
    seed = f'{NAMESPACE}:{family}:{draw}'
    build, mode = fitted.fit(design, family, law, f'{seed}:fit-policy')
    run = partial(fitted.evaluate, design, family, law, build=build)

    def assess(phase, count, intervention=None):
        return run(phase, count=count, intervene=intervention)

    words, actions, commands, period, horizon, scout_charge = timing.scout(design, family, law, seed)
    activity, response = timing.contrasts(words, actions, commands, period)
    points = horizon - max(timing.LAGS) + 1
    activity = np.pad(activity, (0, points - len(activity)))
    response = np.pad(response, (0, points - len(response)))
    grid = np.rint(np.linspace(0, points - 1, timing.MOMENTS)).astype(int)
    orders = dict(evenly_spaced=grid, observation_activity=np.argsort(-activity, kind='stable'),
                  randomized_action_contrast=np.argsort(-response, kind='stable'))
    training = {name: (scout_charge, '', '') for name in orders}
    training['evenly_spaced'] = (0, '', '')
    scores = {'evenly_spaced': np.zeros(points), 'observation_activity': activity,
              'randomized_action_contrast': response}
    baseline = np.empty((2, FOLD_SIZE))
    baseline_charge = 0
    for fold, repeat in product(range(2), range(FOLD_SIZE)):
        records, _, charge, _ = assess(f'{seed}:train:{fold}:{repeat}', 1)
        baseline[fold, repeat] = records[0][1]
        baseline_charge += charge
    for name, count in DENSITIES.items():
        score, charged, effect, informative = terminal_ranks(assess, seed, commands, baseline, points, count)
        orders[name] = sorted(range(points), key=lambda age: (-score[age], min(abs(age - point) for point in grid), age))
        scores[name], training[name] = score, (charged + baseline_charge, effect, informative)

    test_seed = f'{seed}:matched-holdback'
    records, _, _, _ = assess(test_seed, 1)
    original = records[0][1]
    scorecard, cached = [], {}
    for name, ranked in orders.items():
        charged, average_training_effect, informative = training[name]
        for age, length in product(timing.spaced(ranked), (1, 4)):
            key = age, length
            if key not in cached:
                edit = partial(timing.Intervention, position=age, length=length, commands=commands)
                records, _, _, _ = assess(test_seed, 1, edit)
                cached[key] = records[0][1]
            scorecard.append(dict(family=family, law=law, draw=draw, policy_mode=mode, arm=name, position=age,
                                  length=length, score=float(scores[name][age]), gain=original,
                                  edited_gain=cached[key], effect=original - cached[key], charged=charged,
                                  training_effect=average_training_effect, informative_training_share=informative))
    return scorecard


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, required=True)
    cli.add_argument('--draws', type=int, default=8)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    cases = product(fitted.PANELS, timing.passive.LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for group in pool.map(compare, cases) for row in group])

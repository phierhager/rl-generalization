"""Measure which coherent scouting programs discover sparse terminal evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
import numpy as np

from wide_transfer import action_history_return_fit as memory
from wide_transfer import local_scope_action_history as fitting
from wide_transfer import ordered_reading_memory_development as paired
from wide_transfer.history_return_contrast_development import feedback
from wide_transfer.scope_monitor_tasks import KEEP


# Use the exact disclosed cases and frozen feature variants from the preceding diagnostic.
CASES = paired.CASES
NAMESPACE, RESERVED, DRAWS = 'engineering-coherent-pair-source', 2322699, range(2322700, 2322708)
ARMS = 'independent_commands', 'coherent_readings', 'coherent_ordered_pairs'
SCOUT, SEARCH, COMPARE, ASSESS = 8, 56, 4, 32


class RandomPrograms(paired.LocalReferencePolicy):
    """Draw a fixed proposal at reset, retaining its exact weights for later screening."""

    def __init__(self, features, commands, fallback, seed, *, raw):
        width = features.features(features.start(0)).size
        super().__init__(features,np.zeros((width,len(commands))),commands,fallback,memory.model.HISTORY)
        self.random = np.random.default_rng(seed)
        self.programs = []
        self.label_width = len(features.public.codes)
        self.raw = raw

    def start(self, observation):
        weights = self.random.standard_normal(self.weights.shape)
        weights[0] = 0.
        if self.raw:
            weights[self.label_width + 1:] = 0.
        else:
            weights[:self.label_width + 1] = 0.
        self.weights = weights
        self.programs.append(weights)
        return super().start(observation)


def fixed(features, weights):
    def make(commands, fallback):
        return paired.LocalReferencePolicy(features,weights,commands,fallback,memory.model.HISTORY)
    return make


class Reference:
    guards, table = {}, {}

    def __init__(self, fallback):
        self.fallback = fallback
        self.representation = self

    def start(self, _observation):
        return None

    def advance(self, state, _command, _observation):
        return state

    def action(self, _state, _remaining, abort=False):
        return self.fallback if abort else KEEP


def collect(case, law, family, seed, count, factory):
    records, _, charge, scope = feedback.gather(case, family, law, seed, count, factory)
    if scope or len(records) != count:
        raise ValueError('each engineering rollout must preserve the current protected interface')
    return [entry[-1] for entry in records], charge


def measure(case_draw):
    case, draw = case_draw
    design, family, law = CASES[case]
    seed = f'{NAMESPACE}:{family}:{draw}'
    data, commands, pilot_charge, error = feedback.gather(design, family, law, f'{seed}:shared', SCOUT,
        lambda available, fallback: feedback.Uniform(available,fallback,f'{seed}:shared-commands'))
    if error or len(data) != SCOUT:
        raise ValueError('the prefix must share the exact protected scope')
    horizon = design.FAMILIES[family].horizon
    features, _ = fitting.action_capacity(data, commands, None, None, horizon, 48, labels=False)
    ordered = paired.OrderedReadings(features.public, commands)
    rows = []
    for arm in ARMS:
        captured = []
        trials = ordered if arm == ARMS[2] else features

        def make(available, retreat):
            if arm == ARMS[0]:
                return feedback.Uniform(available,retreat,f'{seed}:independent')
            generator = RandomPrograms(trials,available,retreat,20261220 + draw,raw=arm == ARMS[1])
            captured.append(generator.programs)
            return generator

        gains, paid = collect(design, law, family, f'{seed}:search', SEARCH, make)
        if arm == ARMS[0]:
            rows.append(dict(family=family, law=law, draw=draw, arm=arm, fit_charge=pilot_charge + paid,
                             positive=sum(value > 0. for value in gains), positive_80=sum(value >= .8 for value in gains),
                             best_sample=max(gains), mean_sample=mean(gains)))
            continue
        programs, = captured
        if len(programs) != SEARCH:
            raise ValueError('the evaluated proposals must be frozen at each reset')
        winners = sorted(range(SEARCH),key=lambda index:(-gains[index],index))[:3]
        factories = [(fixed(trials, programs[index]) if gains[index] > 0. else lambda _, fallback: Reference(fallback))
                     for index in winners]
        tested = [collect(design, law, family, f'{seed}:screen:{index}', COMPARE, factory)
                  for index, factory in enumerate(factories)]
        chosen = max(range(len(tested)),key=lambda index:mean(tested[index][0]))
        independent, assess_charge = collect(design, law, family, f'{seed}:assessment', ASSESS, factories[chosen])
        rows.append(dict(family=family, law=law, draw=draw, arm=arm, fit_charge=pilot_charge + paid,
                         positive=sum(value > 0. for value in gains), positive_80=sum(value >= .8 for value in gains),
                         best_sample=max(gains), mean_sample=mean(gains),
                         screen_charge=sum(value[1] for value in tested), independent_gain=mean(independent),
                         assess_charge=assess_charge))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        scores = [row for group in pool.map(measure, product(range(len(CASES)),(RESERVED,) if args.smoke else DRAWS)) for row in group]
    write_csv(args.output, scores)

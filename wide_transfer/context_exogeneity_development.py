"""Check whether a discovered readout group moves under the randomized command."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import log
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import contextual_delay_model_development as model
from wide_transfer.scope_monitor_tasks import SECURE
from wide_transfer.panel import REGIMES


VARIANTS = 'independent_renewal', 'command_driven_renewal'


def group_labels(transitions, commands):
    groups = model.reward.direct.policy_options(transitions, commands)
    return {word: index for index, group in enumerate(groups) for word, _ in group[0]}


def transitions(episodes, labels, delay):
    for words, pressed, _ in episodes:
        for age in range(max(model.feedback.DELAYS), len(pressed) - 1):
            before, after = words[age], words[age + 1]
            if before in labels and after in labels:
                yield before, pressed[age - delay], labels[after]


def fit(data):
    before, assigned = defaultdict(Counter), defaultdict(Counter)
    for word, command, response in data:
        before[word][response] += 1
        assigned[word, command][response] += 1
    return before, assigned


def score(data, tables, vocabulary):
    before, assigned = tables
    effects = []
    for word, command, response in data:
        ambient, targeted = before[word], assigned[word, command]
        regularizer = 1. / vocabulary
        effects.append(log((targeted[response] + regularizer) / (targeted.total() + 1.))
                       - log((ambient[response] + regularizer) / (ambient.total() + 1.)))
    return mean(effects)


def study(identity):
    cohort, law, draw = identity
    relative = cohort == 'command_driven_renewal'

    class Changing(model.ContextLag):
        def initialize(self):
            super().initialize()
            self.targets = list(self.targets)
            self.renewals = tuple(self.rng.random() < .30 for _ in range(self.horizon))
            self.exogenous = tuple(self.rng.randrange(3) == 0 for _ in range(self.horizon))

        def update(self, command, regime, active):
            super().update(command, regime, active)
            trigger = command == SECURE if relative else self.exogenous[self.age]
            self.targets[self.age + 1] = (self.targets[self.age] + int(trigger and self.renewals[self.age])) % 3

    design = model.make_design('public_context', variant=Changing)
    seed = f'disclosed-exogenous-readout-test:{draw}'
    feedback = model.feedback
    episodes, commands, charge, scope = feedback.gather(
        design, model.FAMILY, law, seed, 72,
        lambda available, fallback: feedback.Uniform(available, fallback, f'{seed}:assigned'))
    training, selection, validation = episodes[:48], episodes[48:60], episodes[60:]
    _, global_delay, contextual = model.select(training, selection, validation)
    chosen = contextual if contextual[-1] else global_delay
    modal = {key: feedback.modal(votes) for key, votes in chosen[1].items()}
    groups = group_labels(modal, commands)
    size = len(set(groups.values()))
    winner, measured = None, None
    if size > 1 and chosen[-1]:
        variants = [fit(transitions(training, groups, delay)) for delay in feedback.DELAYS]
        prepared = [score(transitions(selection, groups, delay), variants[delay], size) for delay in feedback.DELAYS]
        winner = max(feedback.DELAYS, key=prepared.__getitem__)
        measured = score(transitions(validation, groups, winner), variants[winner], size)
    return dict(draw=draw, law=law, variant=cohort, fit_charge=charge, group_count=size, validated=chosen[-1],
                winner=winner, log_gain=measured, scope_failure=scope)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product(VARIANTS, REGIMES, range(2267100, 2267112))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, list(pool.map(study, cases)))

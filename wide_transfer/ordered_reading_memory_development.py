"""Compare fixed-width ordered reading memory and executed-action memory on disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import action_history_return_fit as memory
from wide_transfer import live_checked_representation_external as checked
from wide_transfer import live_checked_state_scope_transfer_external as later
from wide_transfer import live_report_group_external as grouped
from wide_transfer import local_scope_action_history as fitting
from wide_transfer.history_return_contrast_development import feedback
from wide_transfer.scope_monitor_tasks import KEEP


CASES = ((later, later.tasks.CAROUSEL, 'observation'), (later, later.tasks.ROUTING, 'actions'),
         (checked, 'stochastic_photon_counter_dead_time', 'dynamics'),
         (grouped, 'latent_irregular_order_motif_commitments', 'observation'))
RESERVED, DRAWS = 2322659, range(2322660, 2322664)
FIT, TEST, WIDTH = 64, 32, memory.SKETCH // 2
LAGS = 1, 2, 3, 4, 6, 8


class OrderedReadings(memory.ActionFeatures):
    """Reserve half of the shared sketch for ordered past/current reading pairs."""

    def __init__(self, public, commands):
        super().__init__(public, commands)
        self.empty_pairs = tuple(map(tuple, np.zeros((len(memory.model.DECAY), WIDTH))))

    def start(self, word):
        return (*super().start(word), (self.unknown,) * max(LAGS), self.empty_pairs)

    def advance(self, state, command, word):
        previous = (state[0], *state[4][:-1])
        indicator = np.zeros(WIDTH)
        if word != self.unknown:
            for lag in LAGS:
                earlier = previous[lag - 1]
                if earlier == self.unknown:
                    continue
                hashed = (earlier * 3266489917) ^ (word * 2246822519) ^ (lag * 374761393)
                hashed ^= hashed >> 13
                bucket = 2 + hashed % (WIDTH - 2)
                indicator[bucket] += (1. if hashed & 1024 else -1.) / len(LAGS)
                indicator[lag % 2] += (1. if earlier == word else -1.) / len(LAGS)
        pairs = memory.model.DECAY * state[5] + (1. - memory.model.DECAY) * indicator
        return (*super().advance(state[:4], command, word), previous, tuple(map(tuple, pairs)))

    def features(self, state):
        word, traces, actions, joint, _, pairs = state
        observed = self.public.features(word, traces, memory.model.HISTORY)
        executed = self.actions[list(actions)].ravel()
        combined = np.concatenate((np.asarray(joint)[:, :WIDTH], np.asarray(pairs)), axis=1)
        return np.concatenate((observed, memory.SCALE * executed, memory.SCALE * combined.ravel()))


class LocalReferencePolicy(memory.ActionHistoryPolicy):
    def action(self, state, remaining, abort=False):
        if not abort and state[0] == self.features.unknown:
            return KEEP
        return super().action(state, remaining, abort)


def measure(identity):
    case, draw = identity
    panel, family, law = CASES[case]
    seed = f'engineering-readout-pair-memory:{family}:{draw}'
    training, commands, charge, failed = feedback.gather(panel, family, law, f'{seed}:fit', FIT,
        lambda actions, fallback: feedback.Uniform(actions, fallback, f'{seed}:uniform'))
    if failed or len(training) != FIT:
        raise ValueError('every ordinary fitting reset must preserve its scope')
    horizon = panel.FAMILIES[family].horizon
    base, base_weights = fitting.action_capacity(training, commands, None, None, horizon, 48, labels=False)
    ordered = OrderedReadings(base.public, commands)
    if ordered.features(ordered.start(0)).size != base.features(base.start(0)).size:
        raise ValueError('the two feature maps must have the same width')
    ordered_weights = memory.terminal_weights(training, ordered, horizon)
    offers = [(base, base_weights, 'action', 'terminal'), (ordered, ordered_weights, 'ordered_pair', 'terminal')]
    with np.errstate(divide='ignore'):
        for features, name in ((base, 'action'), (ordered, 'ordered_pair')):
            offers.append((features, memory.teacher_weights(training, features, panel.TASKS[family], law, horizon),
                           name, 'teacher'))
    cells = []
    for features, weights, arm, labels in offers:
        actor = lambda _, fallback: LocalReferencePolicy(features, weights, commands, fallback, memory.model.HISTORY)
        result, available, cost, error = feedback.gather(panel, family, law, f'{seed}:assessment', TEST, actor)
        if error or len(result) != TEST or available != commands:
            raise ValueError('the loop must hold the certified retreat and original catalogue')
        cells.append(dict(family=family, law=law, draw=draw, arm=arm, labels=labels, gain=mean(r[-1] for r in result),
                          fit_charge=charge, assessment_charge=cost, fit_successes=sum(r[-1] > 0. for r in training),
                          feature_dimension=int(weights.shape[0]), support_words=len(features.labels),
                          coefficient_sha256=sha256(weights.tobytes()).hexdigest()))
    return cells


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = [row for cells in pool.map(measure, product(range(len(CASES)), (RESERVED,) if args.smoke else DRAWS)) for row in cells]
    write_csv(args.output, results)

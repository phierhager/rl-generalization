"""Estimate low-order irreversible decision credit from complete terminal payoffs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import additive_return_transition_development as ridge
from wide_transfer import irreversible_credit_order_analysis as order
from wide_transfer import live_numeric_transition_pressure_external as panel
from wide_transfer import terminal_reward_direction_development as protected
from wide_transfer.live_numeric_transition_pressure_external_tasks import COMMANDS, PROGRAMS, ScheduledCommitments
from wide_transfer.history_return_contrast_development import unwrap
from wide_transfer.panel import FALLBACK


DRAWS = range(2309740, 2309756)
FIT, ASSESS = (16, 48, 96), 24
ARMS = 'independent_programs', 'shared_episode_program'
MODELS = 'global_main', 'profile_main', 'profile_main_global_pairs'
STEP_COUNT, PROFILES, MARKER = len(PROGRAMS[0]), ScheduledCommitments.profile_count, ScheduledCommitments.late_marker


def step(reading, profile):
    if 0 < reading < MARKER:
        return reading - 1, 0
    return (profile, reading - MARKER) if reading > MARKER else (profile, -1)


class Policy:
    guards, table, fallback = {}, {}, FALLBACK

    def __init__(self, bank=None, seed=None, shared=False):
        self.bank, self.random = bank, Random(seed) if bank is None else None
        self.representation, self.shared = self, shared

    def start(self, reading):
        program = self.random.choice(PROGRAMS) if self.shared else None
        return self.advance((None, -1, program), FALLBACK, reading)

    def advance(self, state, _previous_command, observation):
        profile, _, program = state
        profile, stage = step(unwrap(observation), profile)
        if stage == 0 and not self.shared:
            program = self.bank[profile] if self.bank is not None else self.random.choice(PROGRAMS)
        return profile, stage, program

    def action(self, state, _remaining, abort=False):
        _, stage, program = state
        if abort:
            return FALLBACK
        return COMMANDS[program[stage]] if stage >= 0 else COMMANDS[0]


def programs(histories):
    index = {command: i for i, command in enumerate(COMMANDS)}
    result = []
    for observations, commands, payout in histories:
        profile, selected, completed = None, [], []
        for word, command in zip(observations, commands):
            profile, turn = step(unwrap(word), profile)
            if turn == 0:
                if selected:
                    raise ValueError('a public start marker interrupted a known program')
            if turn < 0:
                continue
            if turn != len(selected) or profile is None or command not in index:
                raise ValueError('the protected fitting check requires every known scheduled event')
            selected.append(index[command])
            if len(selected) == STEP_COUNT:
                completed.append((profile, tuple(selected)))
                selected = []
        if selected or len(completed) != ScheduledCommitments.slots:
            raise ValueError('each terminal record must expose every complete program')
        result.append((tuple(completed), payout))
    return result


def feature_bank(mode):
    command_features = np.eye(len(COMMANDS)) - 1. / len(COMMANDS)
    profiles = np.eye(PROFILES)
    pairs = tuple(combinations(range(STEP_COUNT), 2))
    features = {}
    for program in PROGRAMS:
        action = command_features[np.asarray(program)]
        local = action.ravel()
        shared_pairs = np.concatenate([np.outer(action[first], action[second]).ravel() for first, second in pairs])
        for profile, tag in enumerate(profiles):
            data = [tag, local]
            if mode != 'global_main':
                data.append(.5 * np.outer(tag, local).ravel())
            if mode == 'profile_main_global_pairs':
                data.append(.5 * shared_pairs)
            features[profile, program] = np.concatenate(data)
    return features


BANKS = {mode: feature_bank(mode) for mode in MODELS}


def fit(records, mode):
    bank = BANKS[mode]
    design = np.asarray([np.mean([bank[item] for item in visits], axis=0) for visits, _ in records])
    values = np.asarray([score for _, score in records])
    weights, _ = ridge.fit_dual(design, values)
    return tuple(max(PROGRAMS, key=lambda option: float(bank[profile, option] @ weights)) for profile in range(PROFILES))


def evaluate(case):
    (family, law), draw = case
    seed = f'engineering-irreversible-credit-acquisition:{family}:{law}:{draw}'
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    results = []
    for arm in ARMS:
        acquire = Policy(seed=f'{seed}:assignment', shared=arm == 'shared_episode_program')
        histories, spent = protected.probe(panel, family, law, f'{seed}:fitting', acquire, FIT[-1])
        records = programs(histories)
        charges = [len(actions) + 1 for _, actions, _ in histories]
        if sum(charges) != spent:
            raise ValueError('account for every command and reset in the protected fitting histories')
        for budget in FIT:
            for mode in MODELS:
                planned = fit(records[:budget], mode)
                outcomes, _ = protected.probe(panel, family, law, f'{seed}:assessment', Policy(bank=planned), ASSESS)
                results.append(dict(family=family, law=law, draw=draw, exploration=arm, model=mode,
                                    fitting_resets=budget, fitting_charge=sum(charges[:budget]),
                                    gain=(mean(payout for _, _, payout in outcomes) - floor) / span,
                                    distinct_programs=len(set(planned))))
    return results


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    roster = product(order.CASES, DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(evaluate, roster) for row in group])

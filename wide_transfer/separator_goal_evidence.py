"""Measure the information in terminal-only separator feedback on disclosed draws."""

import argparse
from functools import partial
from math import ceil, expm1, log, log1p, prod
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_targeted_role_external_tasks import Separator, connected, cut_cost
from wide_transfer.scope_monitor_tasks import KEEP


GOALS = (7, 8)
MASKS = tuple(mask << 1 for mask in range(1 << Separator.vertices))
NAMESPACE = 'disclosed-separator-terminal-evidence'


def minimum_masks(costs, edges, goal):
    feasible = [(cut_cost(costs, mask), mask) for mask in MASKS if not connected(edges, mask, goal)]
    minimum = min(cost for cost, _ in feasible)
    return frozenset(mask for cost, mask in feasible if cost == minimum)


def possibilities(preview):
    costs = tuple(1 + (word - 1) % 4 for word in preview if 1 <= word <= 4 * Separator.vertices)
    edges = tuple(divmod(word - Separator.EDGE, 9) for word in preview if Separator.EDGE <= word < Separator.CHOICE)
    if len(costs) != Separator.vertices or len(edges) != 12:
        raise ValueError('the ordinary readout must reveal all costs and edges before the commitment')
    return tuple(minimum_masks(costs, edges, goal) for goal in GOALS)


class DirectedProbe:
    def __init__(self, goal):
        self.goal = GOALS.index(goal)
        self.preview = []
        self.mask = None

    def __call__(self, word):
        if word == 0:
            self.preview.clear()
            self.mask = None
        if Separator.CHOICE < word <= Separator.CHOICE + Separator.vertices:
            if self.mask is None:
                choices = possibilities(self.preview)
                own, other = choices[self.goal], choices[1 - self.goal]
                self.mask = min(own - other or own)
            return DRIVE[bool(self.mask & (1 << (word - Separator.CHOICE)))]
        self.preview.append(word)
        return KEEP


def rollout(seed, law, command):
    process = Separator(seed, law)
    word = process.reset(law, True, (0., 0.), (False, False))
    readings = []
    for _ in range(process.horizon - 1):
        readings.append(word)
        word, reward, terminal = process.step(command(word), law, True)
    if not terminal:
        raise ValueError('the fixed-law rollout did not return a terminal outcome')
    return tuple(readings), reward


def reset_evidence(draw, simulator_check):
    seed = f'{NAMESPACE}:{draw}'
    words, baseline = rollout(seed, 'stationary', lambda _: KEEP)
    if baseline != Separator.baseline:
        raise ValueError('the reference must remain at the declared payout')
    blocks = tuple(possibilities(words[start:start + Separator.period])
                   for start in range(0, len(words), Separator.period))
    common = tuple(left & right for left, right in blocks)
    denominator = len(MASKS) ** len(blocks)
    uniform = tuple(prod(len(choices[goal]) for choices in blocks) / denominator for goal in range(len(GOALS)))
    joint = prod(map(len, common)) / denominator
    separates = tuple(any(own[goal] - own[1 - goal] for own in blocks) for goal in range(len(GOALS)))
    replay_rows = []
    if simulator_check:
        for goal, discriminates in zip(GOALS, separates, strict=True):
            for actual, law in zip(GOALS, ('stationary', 'objective'), strict=True):
                observed, reward = rollout(seed, law, DirectedProbe(goal))
                expected = goal == actual or not discriminates
                if observed != words or (reward > baseline) != expected:
                    raise ValueError('the public-history likelihood and directed payoff must match the simulator')
                replay_rows.append(dict(draw=draw, probe_goal=goal, actual_goal=actual,
                                        distinguishes=discriminates, gain=(reward - baseline) / Separator.width))
    return dict(uniform_7=uniform[0], uniform_8=uniform[1], uniform_same_success=joint,
                uniform_separation=sum(uniform) - 2 * joint, directed_7=separates[0], directed_8=separates[1],
                both_goals_possible=all(common)), replay_rows


def resets_for(probability, error):
    if probability == 0.:
        return None
    return 1 if probability == 1. else ceil(log(error) / log1p(-probability))


def report(resets, checks, output):
    data, replays = [], []
    for index in range(resets):
        row, replay = reset_evidence(2090100 + index, index < checks)
        data.append(row)
        replays.extend(replay)
    average = {field: mean(row[field] for row in data) for field in data[0]}
    extra = {f'{field}_resets_for_95': resets_for(average[field], .05)
             for field in ('uniform_separation', 'directed_7', 'directed_8')}
    found = {f'found_by_128_{goal}': -expm1(128 * log1p(-average[f'uniform_{goal}']))
             for goal in GOALS}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'separator-goal-evidence.csv', [dict(resets=resets, replay_checks=len(replays),
                                                            **average, **extra, **found)])
    write_csv(output / 'separator-goal-evidence-replays.csv', replays)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resets', type=int, default=4096)
    parser.add_argument('--checks', type=int, default=128)
    args = parser.parse_args()
    if not 1 <= args.checks <= args.resets:
        parser.error('choose a positive replay count at or below the number of resets')
    report(args.resets, args.checks, args.output)

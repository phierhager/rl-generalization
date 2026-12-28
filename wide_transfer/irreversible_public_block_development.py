"""Recover recurring public commitment blocks without given stage or context labels."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from importlib import import_module
from itertools import combinations, product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import irreversible_directional_bank_development as earlier
from wide_transfer import irreversible_program_bank_development as ranking
from wide_transfer.scope_monitor_tasks import KEEP


credit = ranking.credit
DRAWS = range(2310090, 2310098)
SCOUTS, ASSESS = 8, 16
MAX_BLOCK_WIDTH = 5


@dataclass(frozen=True)
class Block:
    idle: int
    suffix: tuple[int, ...]

    def visits(self, readings):
        active = tuple((index, word) for index, word in enumerate(readings) if word != self.idle)
        width = 1 + len(self.suffix)
        if len(active) < 3 * width or len(active) % width:
            return ()
        visits = []
        for index in range(0, len(active), width):
            window = active[index:index + width]
            words = tuple(word for _, word in window)
            if words[0] in self.suffix or words[1:] != self.suffix:
                return ()
            visits.append((words[0], tuple(age for age, _ in window)))
        return tuple(visits)


def infer(paths):
    """Search on the first half of complete scouts and check a unique schema on the rest."""
    training, validation = paths[:len(paths)//2], paths[len(paths)//2:]
    if min(len(training), len(validation)) < 3 or not all(paths):
        return None
    idle = Counter(word for words in training for word in words).most_common(1)[0][0]
    if any(words.count(idle) <= len(words)//2 for words in paths):
        return None
    active = tuple(word for word in training[0] if word != idle)
    candidates = []
    for width in range(2, MAX_BLOCK_WIDTH + 1):
        suffix = active[1:width]
        if len(set(suffix)) != width - 1:
            continue
        candidate = Block(idle, suffix)
        fitted = [candidate.visits(words) for words in training]
        if all(fitted) and len({label for visits in fitted for label, _ in visits}) >= 2:
            candidates.append(candidate)
    if len(candidates) == 1 and all(candidates[0].visits(words) for words in validation):
        return candidates[0]
    return None


class Actor:
    guards, table, fallback = {}, {}, credit.FALLBACK

    def __init__(self, block=None, choices=(), seed=None, policy=None):
        self.block, self.choices, self.policy = block, choices, policy
        self.random = Random(seed) if seed is not None else None
        self.representation = self

    def start(self, observation):
        return self.advance((-1, (), KEEP), KEEP, observation)

    def advance(self, state, _command, observation):
        stage, plan, _ = state
        word = credit.unwrap(observation)
        if self.block is None or stage == -2 or word == self.block.idle:
            return stage, plan, KEEP
        if stage == -1 and word not in self.block.suffix:
            if self.policy is None:
                plan = self.random.choice(self.choices)
            else:
                plan = self.policy.get(word, self.choices[0])
            return 0, plan, credit.COMMANDS[plan[0]]
        if stage >= 0 and word == self.block.suffix[stage]:
            following = -1 if stage + 1 == len(self.block.suffix) else stage + 1
            return following, plan, credit.COMMANDS[plan[stage + 1]]
        return -2, (), KEEP

    def action(self, state, _remaining, abort=False):
        return self.fallback if abort else state[-1]


def complete_programs(block, evidence, actions=credit.COMMANDS):
    command_indices = {command: index for index, command in enumerate(actions)}
    results = []
    for words, commands, payout in evidence:
        visits = block.visits(tuple(map(credit.unwrap, words[:len(commands)])))
        if not visits:
            return []
        if any(commands[age] not in command_indices for _, ages in visits for age in ages):
            return []
        results.append((tuple((label, tuple(command_indices[commands[age]] for age in ages))
                              for label, ages in visits), payout))
    return results


def features(labels, options, command_count=len(credit.COMMANDS)):
    command_axis = np.eye(command_count) - 1. / command_count
    tag_axis = np.eye(len(labels))
    blocks = np.asarray([command_axis[list(option)] for option in options])
    local = blocks.reshape((len(options), -1))
    pairs = np.concatenate([np.einsum('ni,nj->nij', blocks[:, left], blocks[:, right]).reshape(len(options), -1)
                            for left, right in combinations(range(blocks.shape[1]), 2)], axis=1)
    return {(label, option): np.r_[tag, local[index], .5*np.outer(tag, local[index]).ravel(), .5*pairs[index]]
            for label, tag in zip(labels, tag_axis, strict=True) for index, option in enumerate(options)}


def fit(records, fields, offset=None):
    offsets = offset or {}
    matrix = np.asarray([np.mean([fields[item] for item in visits], axis=0) for visits, _ in records])
    observed = np.asarray([payout - mean(offsets.get(item, 0.) for item in visits) for visits, payout in records])
    return credit.ridge.fit_dual(matrix, observed)


def trial(panel, family, law, seed, block, floor, span):
    def run(label, actor, count):
        return credit.protected.probe(panel, family, law, f'{seed}:{label}', actor, count)

    width = 1 + len(block.suffix)
    options = tuple(product(range(len(credit.COMMANDS)), repeat=width))
    source, spent = run('fit', Actor(block, options, f'{seed}:fit-choice'), ranking.SOURCE)
    records = complete_programs(block, source)
    if not records:
        return None
    source_labels = tuple(sorted({label for visits, _ in records for label, _ in visits}))
    fields = features(source_labels, options)
    weights, intercept = fit(records, fields)
    predicted = np.asarray([[float(fields[label, option] @ weights) + intercept for option in options]
                            for label in source_labels])
    bank_positions = ranking.choose_bank(predicted)
    bank = tuple(options[index] for index in bank_positions)
    review, spent_review = run('review', Actor(block, bank, f'{seed}:review-choice'), ranking.REVIEW)
    records = complete_programs(block, review)
    if not records:
        return None
    labels = tuple(sorted(set(source_labels) | {label for visits, _ in records for label, _ in visits}))
    by_label = dict(zip(source_labels, predicted[:, bank_positions], strict=True))
    by_default = predicted[:, bank_positions].mean(axis=0)
    offset = {(label, option): float(value) for label in labels
              for option, value in zip(bank, by_label.get(label, by_default), strict=True)}
    tags = np.eye(len(labels))
    choices = np.eye(len(bank)) - 1. / len(bank)
    bank_features = {(label, option): np.r_[tag, choice, .5*np.outer(tag, choice).ravel()]
                     for label, tag in zip(labels, tags, strict=True)
                     for option, choice in zip(bank, choices, strict=True)}
    correction, _ = fit(records, bank_features, offset)
    choice = {label: max(bank, key=lambda option: offset[label, option] + bank_features[label, option] @ correction)
              for label in labels}
    test, spent_test = run('assessment', Actor(block, bank, policy=choice), ASSESS)
    validity = sum(bool(block.visits(tuple(map(credit.unwrap, words[:len(commands)]))))
                   for words, commands, _ in test)
    return dict(gain=(mean(payout for _, _, payout in test) - floor) / span,
                fitting_cost=spent + spent_review, test_cost=spent_test, test_valid=validity,
                context_count=len(labels), proposals=len(options))


def named_block(task, law):
    def encode(word):
        return (word*task.scale + task.offset) % task.modulus if law == 'observation' else word

    return Block(encode(0), tuple(encode(task.late_marker + turn) for turn in range(1, credit.STEP_COUNT)))


def evaluate(case, panels, negatives):
    (family, law), draw = case
    panel = import_module(panels[family])
    seed = f'engineering-irreversible-public-block:{family}:{law}:{draw}'
    evidence, spent = credit.protected.probe(panel, family, law, f'{seed}:scouts', Actor(), SCOUTS)
    paths = tuple(tuple(map(credit.unwrap, words[:len(commands)])) for words, commands, _ in evidence)
    block = infer(paths)
    row = dict(family=family, law=law, draw=draw, scouting_cost=spent, found=block is not None,
               expected=family not in negatives)
    if family in negatives:
        return [dict(row, arm='inferred')]
    truth = named_block(panel.TASKS[family], law)
    row.update(identified_correctly=block == truth, width=len(block.suffix) + 1 if block else 0)
    first_check = list(paths[SCOUTS//2])
    first, second = truth.visits(first_check)[0][1][1:3]
    first_check[first], first_check[second] = first_check[second], first_check[first]
    changed = (*paths[:SCOUTS//2], tuple(first_check), *paths[SCOUTS//2+1:])
    row.update(rejected_interrupted_check=infer(changed) is None)
    floor, span = panel.FAMILIES[family].baseline, panel.ceiling(family, law) - panel.FAMILIES[family].baseline
    known = trial(panel, family, law, seed, truth, floor, span)
    inferred = trial(panel, family, law, seed, block, floor, span) if block else None
    return [dict(row, arm=arm, **(values or {})) for arm, values in (('granted', known), ('inferred', inferred))]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    cases = (*credit.order.CASES, *earlier.ADDITIONAL_CASES)
    panels = {family: credit.panel.__name__ for family, _ in credit.order.CASES}
    panels.update({family: earlier.additional.__name__ for family, _ in earlier.ADDITIONAL_CASES})
    negative = (credit.order.disclosed.SHUNT, credit.order.disclosed.CARRIER)
    panels.update({family: credit.panel.__name__ for family in negative})
    roster = product((*cases, *((family, 'observation') for family in panels)), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(partial(evaluate, panels=panels, negatives=negative), roster)
                                for row in group])

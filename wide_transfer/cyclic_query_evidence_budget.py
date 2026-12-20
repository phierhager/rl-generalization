"""Compute exact acquisition probabilities for connected cue and action evidence."""

import argparse
from itertools import product
from math import comb, isclose
from pathlib import Path

import numpy as np

from confirmatory.study import write_json


CUES, COMMANDS, CYCLES = 4, 4, 2
REVEAL = .28
TARGETS = .80, .90, .95
EDGES = tuple(product(range(CUES), range(CUES, CUES + COMMANDS)))
VERTICES = CUES + COMMANDS
STATES = np.arange(1 << len(EDGES), dtype=np.int32)
NEXT = np.asarray([STATES | (1 << index) for index in range(len(EDGES))]).reshape(CUES, COMMANDS, -1)


def admissible(mask):
    if mask.bit_count() < VERTICES - 1 + CYCLES:
        return False
    neighbors = [0] * VERTICES
    for index, (left, right) in enumerate(EDGES):
        if mask & (1 << index):
            neighbors[left] |= 1 << right
            neighbors[right] |= 1 << left
    reached = 1
    while True:
        expanded = reached
        for node, adjacent in enumerate(neighbors):
            if reached & (1 << node):
                expanded |= adjacent
        if expanded == reached:
            return reached == (1 << VERTICES) - 1
        reached = expanded


def choose_active(values):
    return values[NEXT].max(axis=1).mean(axis=0)


def choose_random(values):
    return values[NEXT].mean(axis=(0, 1))


def budgets(target, choose, *, clock):
    revealed = hidden = target.astype(float)
    results = {}
    for count in range(1, 4097):
        updated = choose(revealed)
        if clock:
            revealed, hidden = (REVEAL * updated + (1. - REVEAL) * hidden,
                                REVEAL * revealed + (1. - REVEAL) * hidden)
        else:
            revealed = updated
        chance = float(revealed[0])
        for threshold in TARGETS:
            if chance >= threshold and threshold not in results:
                results[threshold] = dict(budget=count, probability=chance)
        if len(results) == len(TARGETS):
            return results
    raise ValueError('the finite graph failed to reach a stated acquisition probability')


def solve():
    connected = np.asarray([admissible(int(mask)) for mask in STATES])
    complete = STATES == STATES[-1]
    empty = complete.astype(float)
    for _ in range(32):
        empty = choose_random(empty)
    coupon = sum((-1) ** index * comb(len(EDGES), index) * (1. - index / len(EDGES)) ** 32
                 for index in range(len(EDGES) + 1))
    if not isclose(float(empty[0]), coupon, rel_tol=0., abs_tol=1.e-12):
        raise ValueError('the table comparator must reproduce uniform coupon collection')
    rows = {}
    for label, terminal in (('additive_cycles', connected), ('complete_table', complete)):
        for method, choose in (('directed', choose_active), ('uniform', choose_random)):
            rows[f'{label}_{method}'] = dict(revealed_edges=budgets(terminal, choose, clock=False),
                                           interactions=budgets(terminal, choose, clock=True))
    return dict(cues=CUES, commands=COMMANDS, required_cycles=CYCLES, reveal_probability=REVEAL, budgets=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, solve())

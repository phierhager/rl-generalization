"""Measure simpler decision references for the registered pressure and repair tasks."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import pressure_memory_transfer_external as design
from wide_transfer import pressure_memory_transfer_external_tasks as tasks
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.panel import FALLBACK
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


def majority(samples, error):
    return sum(Fraction(comb(samples, wrong), 2 if 2 * wrong == samples else 1) *
               error ** wrong * (1 - error) ** (samples-wrong) for wrong in range(samples // 2 + 1))


def interval_rows():
    error = Fraction(35, 1000)
    rows = [dict(family=tasks.SEARCH, law='all_ordinary', method='one_view_only', trials=0,
                 gain=float(Fraction(1, 16)))]
    for compare, calibrate in ((1, 1), (1, 3), (2, 3), (3, 3), (5, 5), (11, 11)):
        left, right = majority(compare, error), majority(calibrate, error)
        win = left * right + (1 - left) * (1 - right)
        rows.append(dict(family=tasks.SEARCH, law='all_ordinary', method=f'compare_{compare}_calibrate_{calibrate}',
                         trials=4 * (compare + calibrate), gain=float(win ** 4)))
    return rows


def flow_rows():
    rows = []
    for law in ('stationary', 'dynamics', 'objective', 'observation', 'actions'):
        chances = []
        for case in range(12):
            graph = tasks.flow_graph(case)
            targets = Counter(tasks.flow_balance(graph, decisions, law == 'dynamics')
                              for decisions in product((-1, 1), repeat=8))
            chances.append(max(targets.values()) / 256)
        rows.append(dict(family=tasks.FLOW, law=law, method='knows_graph_discards_target', trials=12 * 256,
                         gain=mean(chances)))
    return rows


def tableau_rows():
    roots, nodes, range_at = tasks.klondike_catalogue()

    def score(root, node, changed, goal):
        if nodes[node].children[changed]:
            return 0.
        low, high = range_at(root, changed, goal)
        return (nodes[node].scores[goal] - low) / (high - low)

    def fixed(root, sequence, changed, goal):
        node = root
        for move in sequence:
            choices = nodes[node].children[changed]
            if move < len(choices):
                node = choices[move]
        return score(root, node, changed, goal)

    def greedy(root, changed, goal):
        node = root
        while nodes[node].children[changed]:
            node = max(nodes[node].children[changed], key=lambda child: nodes[child].scores[goal])
        return score(root, node, changed, goal)

    rows = []
    for law in ('stationary', 'dynamics', 'objective', 'observation', 'actions'):
        changed, goal = law == 'dynamics', int(law == 'objective')
        static = max(mean(fixed(root, sequence, changed, goal) for root in roots)
                     for sequence in product(range(3), repeat=3))
        local = mean(greedy(root, changed, goal) for root in roots)
        rows.extend((dict(family=tasks.NATIVE, law=law, method='best_three_fixed_slots', trials=24 * 27, gain=static),
                     dict(family=tasks.NATIVE, law=law, method='greedy_native_successor', trials=24, gain=local)))
    return rows


class FixedImpedance:
    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, command):
        self.command, self.representation = command, self

    def start(self, _observation):
        return None

    def advance(self, _state, _action, _observation):
        return None

    def action(self, _state, _remaining, abort=False):
        return self.fallback if abort else self.command


def wave_rows():
    rows = []
    for law in ('stationary', 'dynamics', 'objective', 'observation', 'actions'):
        for slot, command in enumerate(tasks.COMMANDS):
            world = design.Episodes(tasks.WAVE, law, 0, f'independent-fixed-impedance:{law}')
            try:
                cap, floor = world.pressure_capability(), world.baseline
                reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
                policy = DeadlineController(FixedImpedance(command))
                trials = [authenticated_reset(world, reader, policy, cap.catalogue.ordinary, floor, lambda _: world.raw)
                          for _ in range(128)]
                if any(not verified or raw < floor for _, raw, _, verified in trials):
                    raise ValueError('a fixed impedance trial failed the ordinary protection check')
                gain = (mean(raw for _, raw, _, _ in trials) - floor) / (design.ceiling(tasks.WAVE, law) - floor)
                rows.append(dict(family=tasks.WAVE, law=law, method=f'fixed_impedance_{slot}', trials=len(trials), gain=gain))
            finally:
                world.close()
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    write_csv(args.output, interval_rows() + flow_rows() + tableau_rows() + wave_rows())

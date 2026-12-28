"""Test whether exploring beyond repeated public contexts exposes sparse returns."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import first_disagreement_comparison as evidence
from wide_transfer import live_report_group_external as panel
from wide_transfer import repeated_history_assignment_development as scouts
from wide_transfer.live_report_group_external_tasks import RETRIEVAL
from wide_transfer.panel import REGIMES


DRAWS = range(2310780, 2310788)
CLOCKS = 8, 24, 96
ARMS = 'repeated_context', 'reachable_untried_command'
uniform = scouts.model.feedback.Uniform
unwrap = scouts.model.unwrap
live = evidence.fitted


class ReachableUntried(uniform):
    """Use tested local replies to reach contexts with a still untried command."""

    def start(self, observation):
        self.tested = defaultdict(Counter)
        self.replies = defaultdict(set)
        return unwrap(observation), None

    def advance(self, state, command, observation):
        after = unwrap(observation), state[0]
        if command in self.commands:
            self.replies[state, command].add(after)
        return after

    def unknown(self, state):
        return [command for command in self.commands if not self.tested[state][command]]

    def search(self, state):
        seen = {state}
        pending = deque([(state, None)])
        while pending:
            current, first = pending.popleft()
            if first is not None and self.unknown(current):
                return first
            for command in self.commands:
                responses = self.replies[current, command]
                if len(responses) != 1:
                    continue
                successor, = responses
                if successor not in seen:
                    seen.add(successor)
                    pending.append((successor, command if first is None else first))
        return None

    def action(self, state, _remaining, abort=False):
        if abort:
            return self.fallback
        untried = self.unknown(state)
        if untried:
            choice = self.random.choice(untried)
        else:
            choice = self.search(state)
            if choice is None:
                visits = self.tested[state]
                least = min(visits.values())
                choice = self.random.choice([command for command in self.commands if visits[command] == least])
        self.tested[state][choice] += 1
        return choice


def milestones(history, law):
    """Native-only evaluator for public preparation states, never passed to the scout."""
    words, actions, _ = history
    mechanism = panel.TASKS[RETRIEVAL]
    inverse = pow(mechanism.scale, -1, mechanism.modulus)
    raw = [unwrap(word) for word in words[:len(actions)]]
    if law == 'observation':
        raw = [(word-mechanism.offset)*inverse % mechanism.modulus for word in raw]
    flags = [(word-1) % 8 for word in raw if word]
    return (any(flag & 2 for flag in flags), any(flag & 1 for flag in flags),
            any((flag & 3) == 1 for flag in flags))


def compare(case):
    family, law, draw = case
    seed = f'disclosed-protected-context-frontier:{family}:{law}:{draw}'
    floor = panel.FAMILIES[family].baseline
    rows = []
    prior_charges = None
    for arm, method in zip(ARMS, (scouts.Repeated, ReachableUntried), strict=True):
        def collect(trials, capability):
            fallback = trials.world.interface.fallback
            commands = tuple(sorted(set(capability.allowed_commands) - {fallback}))
            logger = live.DeadlineController(method(commands, fallback, f'{seed}:commands'))
            return live.histories(trials.gather(logger, CLOCKS[-1], 'context_frontier_scout'))

        histories, charge = evidence.protected(panel, family, law, seed, CLOCKS[-1], collect)
        discoveries = [value > floor for _, _, value in histories]
        counts = [len(set(zip(words[:len(actions)], (None, *words[:len(actions)-1]), strict=True)))
                  for words, actions, _ in histories]
        charges = [len(actions)+1 for _, actions, _ in histories]
        if sum(charges) != charge:
            raise ValueError('the discovery clock must charge each protected reset and command')
        if prior_charges is not None and charges != prior_charges:
            raise ValueError('the registered reset clocks in this comparison must have equal interaction charges')
        prior_charges = charges
        stages = [milestones(history, law) for history in histories] if family == RETRIEVAL else []
        for size in CLOCKS:
            candidates = discoveries[:size]
            row = dict(family=family, law=law, draw=draw, arm=arm, resets=size, charge=sum(charges[:size]),
                       positive=sum(candidates), discovered=any(candidates), contexts=sum(counts[:size])/size,
                       first_positive=next((i for i, positive in enumerate(candidates, 1) if positive), None))
            if stages:
                for label, values in zip(('key', 'door', 'drop'), zip(*stages[:size], strict=True), strict=True):
                    row[label] = sum(values)
            rows.append(row)
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    roster = product(panel.NOMINATIONS, sorted(REGIMES), DRAWS[:1] if args.smoke else DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for group in pool.map(compare, roster) for row in group])

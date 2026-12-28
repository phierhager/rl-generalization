"""Fit opening actions and history-dependent responses from complete protected returns."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer.scope_monitor_tasks import KEEP


NAMESPACE = 'disclosed-role-conditioned-credit'
RESERVE, DRAWS = 2326399, range(2326400, 2326408)
SWEEP_RESERVE, SWEEP_DRAWS = 2326499, range(2326500, 2326512)
FIT, ASSESS = 64, 24
BUDGETS = 16, 32, 48, FIT
ACQUISITION, MEMORY = ('independent', 'coherent'), ('reactive', 'remember')
CASES = tuple(case for case in roles.CASES if case[2] != 'aliased')
evidence = roles.collection.evidence


@dataclass(frozen=True)
class State:
    role: int = -1
    expected: int = 0
    head: int | None = None
    previous: int | None = None
    word: int | None = None
    opening: int = KEEP


class Actor:
    guards, table = {}, {}

    def __init__(self, pattern, fallback):
        self.pattern, self.fallback = pattern, fallback
        self.representation = self
        self.phases = {word: index for index, lane in enumerate(pattern.words) for word in lane}
        self.final = len(pattern.words) - 1

    def start(self, observation):
        return self.advance(State(), KEEP, observation)

    def advance(self, state, command, observation):
        word = roles.collection.unwrap(observation)
        opening = command if state.role == 0 else state.opening
        if word == self.pattern.idle:
            return replace(state, role=-1, opening=opening)
        phase = self.phases.get(word)
        if phase == 0:
            return State(role=0, expected=1, head=word, word=word)
        if phase != state.expected or state.head is None:
            return State()
        return State(phase, (phase + 1) % len(self.pattern.words), state.head, state.word, word, opening)

    def action(self, state, remaining, abort=False):
        if abort:
            return self.fallback
        if state.role == 0:
            return self.acquire(state.head)
        if state.role == self.final:
            return self.respond(state.head, state.previous, state.word, state.opening)
        return state.opening if state.role > 0 else KEEP


class Logger(Actor):
    def __init__(self, pattern, commands, fallback, seed, coherent):
        super().__init__(pattern, fallback)
        self.random, self.commands, self.coherent = Random(seed), commands, coherent

    def start(self, observation):
        self.bindings = {}
        return super().start(observation)

    def random_assignment(self, key):
        if not self.coherent:
            return self.random.choice(self.commands)
        if key not in self.bindings:
            self.bindings[key] = self.random.choice(self.commands)
        return self.bindings[key]

    def acquire(self, head):
        return self.random_assignment(('opening', head))

    def respond(self, head, previous, word, opening):
        return self.random_assignment(('response', head, previous, word, opening))


def blocks(tape, actor):
    words, actions, _ = tape
    state = actor.start(words[0])
    observed = []
    for index, command in enumerate(actions):
        if state.role == actor.final:
            observed.append((state.head, state.previous, state.word, state.opening, command))
        if index + 1 < len(actions):
            state = actor.advance(state, command, words[index + 1])
    return observed


class Credit(Actor):
    def __init__(self, pattern, commands, fallback, dataset, remembered):
        super().__init__(pattern, fallback)
        self.remembered = remembered
        self.head_rank = {word: index for index, word in enumerate(sorted(pattern.words[0]))}
        self.previous_rank = {word: index for index, word in enumerate(sorted(pattern.words[-2]))}
        self.final_rank = {word: index for index, word in enumerate(sorted(pattern.words[-1]))}
        self.commands = commands
        episodes = [(blocks(history, self), history[-1]) for history in dataset]
        self.usable_episodes = sum(bool(observed) for observed, _ in episodes)
        self.fitted = self.usable_episodes >= .75 * len(episodes)
        self.openings = {}
        self.support = Counter()
        if not self.fitted:
            return
        logged = [self.counts(episode) for episode, _ in episodes]
        design_keys = sorted({key for row in logged for key in row})
        locations = {key: index for index, key in enumerate(design_keys)}
        design = np.zeros((len(episodes), len(design_keys)))
        complete = max(len(observed) for observed, _ in episodes)
        for index, row in enumerate(logged):
            for key, count in row.items():
                design[index, locations[key]] = count / complete
        scores = np.asarray([payoff for _, payoff in episodes])
        design -= design.mean(axis=0)
        dual = np.linalg.solve(design @ design.T + .02 * np.eye(len(episodes)), scores - scores.mean())
        self.weights = dict(zip(design_keys, design.T @ dual, strict=True))
        self.support = Counter((opening, word, action) for observed, _ in episodes for _, _, word, opening, action in observed)
        contexts = defaultdict(Counter)
        for observed, _ in episodes:
            for head, previous, word, opening, _ in observed:
                contexts[head, opening][previous, word] += 1
        for head in self.head_rank:
            compared = {}
            for opening in commands:
                counts = contexts[head, opening]
                if counts.total() >= 4:
                    compared[opening] = sum(count * self.value(head, previous, word, opening,
                                            self.respond(head, previous, word, opening))
                                            for (previous, word), count in counts.items()) / counts.total()
            if compared:
                self.openings[head] = max(compared, key=compared.__getitem__)

    def features(self, head, previous, word, opening, action):
        result = ((0, opening), (1, action), (2, opening, action), (3, word, action), (4, opening, word, action))
        if not self.remembered:
            return result
        relative = (self.previous_rank[previous] - self.head_rank[head]) % len(self.head_rank)
        return (*result, (5, relative, action), (6, opening, relative, action),
                (7, opening, self.final_rank[word], relative, action), (8, opening, head, previous, action))

    def counts(self, episode):
        return Counter(key for sample in episode for key in self.features(*sample))

    def value(self, head, previous, word, opening, action):
        return sum(self.weights.get(key, 0.) for key in self.features(head, previous, word, opening, action))

    def acquire(self, head):
        return self.openings.get(head, KEEP)

    def respond(self, head, previous, word, opening):
        supported = [action for action in self.commands if self.support[opening, word, action] >= 2]
        return max(supported, key=lambda action: self.value(head, previous, word, opening, action), default=KEEP)


def assess(identity, sweep=False):
    (source, family, law), draw = identity
    panel = roles.DESIGNS[source]
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    budgets = BUDGETS if sweep else (FIT,)

    def gather(stage, count, factory):
        data, commands, charge, failed = evidence.gather(panel, family, law, f'{seed}:{stage}', count, factory)
        if failed or len(data) != count:
            raise ValueError('sense and respond experiments need complete protected receipts')
        return data, commands, charge

    raw, choices, scouting = gather('scout', 2 * roles.FOLD,
                                    lambda commands, fallback: evidence.Uniform(commands, fallback, f'{seed}:uniform'))
    words = [tuple(map(roles.collection.unwrap, observations[:len(actions)])) for observations, actions, _ in raw]
    pattern = roles.infer(words[:roles.FOLD])
    identified = bool(pattern and roles.check(words[roles.FOLD:], pattern)['passed'] and KEEP in choices)
    common = dict(family=family, law=law, draw=draw, identified=identified, scouting_charge=scouting)
    if not identified:
        return [dict(common, **({'fit_resets': budget} if sweep else {}), acquisition=method, memory=mode, gain=0.)
                for method, mode, budget in product(ACQUISITION, MEMORY, budgets)]
    output = []
    for acquisition in ACQUISITION:
        data, commands, charged = gather('fit', FIT, lambda allowed, fallback: Logger(
            pattern, allowed, fallback, f'{seed}:programs', acquisition == 'coherent'))
        if sweep and sum(len(actions) + 1 for _, actions, _ in data) != charged:
            raise ValueError('the observed reset and command charges must reconcile for the prefix comparison')
        for memory, budget in product(MEMORY, budgets):
            model = None

            def fitted(allowed, fallback):
                nonlocal model
                model = Credit(pattern, allowed, fallback, data[:budget], memory == 'remember')
                return model

            judgments, _, evaluation_charge = gather('assessment', ASSESS, fitted)
            fit_charge = sum(len(actions) + 1 for _, actions, _ in data[:budget]) if sweep else charged
            output.append(dict(common, **({'fit_resets': budget} if sweep else {}), acquisition=acquisition, memory=memory,
                               gain=mean(record[-1] for record in judgments), fit_charge=fit_charge,
                               evaluation_charge=evaluation_charge, commands=len(commands), roles=len(pattern.words),
                               fit=model.fitted, usable_fit_resets=model.usable_episodes))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--budget-sweep', action='store_true')
    args = parser.parse_args()
    reserved, draws = (SWEEP_RESERVE, SWEEP_DRAWS) if args.budget_sweep else (RESERVE, DRAWS)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = pool.map(partial(assess, sweep=args.budget_sweep), product(CASES, (reserved,) if args.smoke else draws))
        write_csv(args.output, [row for group in rows for row in group])

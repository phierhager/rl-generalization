"""First assessments of native pegging, radiative control, coded replies and graph assignment."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from random import Random

import numpy as np

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE, RADIATIVE, CODING, COLORING, REFUSAL = (
    'native_cribbage_pegging_objectives', 'stochastic_radiative_emitter', 'delayed_ternary_code_recovery',
    'irreversible_weighted_graph_coloring', 'ternary_code_unprotected',
)
NOMINATIONS = {NATIVE: 'objective', RADIATIVE: 'dynamics', CODING: 'observation', COLORING: 'actions'}
OPTIONS = FAST, SECURE, REVERSE


@lru_cache(maxsize=1)
def native():
    import pyspiel

    return pyspiel.load_game('cribbage')


def scores(state, side):
    line = next(line for line in str(state).splitlines() if line.startswith('Scores:'))
    points = tuple(int(value) for value in line.split()[1:])
    own, other = points[side], points[1 - side]
    return own - other, -other


def playable(state):
    return ('Phase: Play\n' in str(state) and not state.is_chance_node()
            and not state.is_terminal() and 'Round: 0\n' in str(state))


def other_turns(state, side, revised):
    while playable(state) and state.current_player() != side:
        options = sorted(state.legal_actions())
        state = state.child(options[-1 if revised else 0])
    return state


@dataclass(frozen=True)
class Peg:
    values: tuple
    children: tuple


def pegging_tree(state, side, depth, nodes):
    index = len(nodes)
    nodes.append(None)
    options = sorted(state.legal_actions()) if depth and playable(state) and state.current_player() == side else ()
    branches = tuple(tuple(pegging_tree(other_turns(state.child(action), side, changed), side, depth - 1, nodes)
                          for changed in (False, True)) for action in (options[0], options[-1])) if options else ()
    nodes[index] = Peg(scores(state, side), branches)
    return index


def pegging_extrema(nodes, index, revised, goal):
    entry = nodes[index]
    values = [entry.values[goal]]
    for branch in entry.children:
        values.extend(pegging_extrema(nodes, branch[revised], revised, goal))
    return min(values), max(values)


@lru_cache(maxsize=1)
def pegging_catalogue():
    random = Random('native-cribbage-pegging-after-clock-motion-seal')
    roots, nodes, visited = [], [], set()
    for _ in range(800):
        state = native().new_initial_state()
        while not playable(state) and not state.is_terminal():
            if state.is_chance_node():
                values, weights = zip(*state.chance_outcomes(), strict=True)
                action = random.choices(values, weights=weights)[0]
            else:
                action = random.choice(state.legal_actions())
            state.apply_action(action)
        if not playable(state):
            continue
        state.apply_action(random.choice(state.legal_actions()))
        if not playable(state) or len(state.legal_actions()) < 2 or str(state) in visited:
            continue
        first = len(nodes)
        root = pegging_tree(state, state.current_player(), 3, nodes)
        if all(low < high for low, high in (pegging_extrema(nodes, root, shift, goal)
                                            for shift, goal in product((False, True), range(2)))):
            roots.append(root)
            visited.add(str(state))
            if len(roots) == 40:
                break
        else:
            del nodes[first:]
    if len(roots) != 40:
        raise ValueError('forty native pegging positions must have headroom in both response laws and objectives')
    return tuple(roots), tuple(nodes)


@lru_cache(maxsize=16384)
def peg_range(index, revised, goal):
    return pegging_extrema(pegging_catalogue()[1], index, revised, goal)


class NativePegging(DelayedChallenge):
    """Choose native legal pegging moves under changing score objectives."""

    horizon, baseline, ceiling = 117, .221, .971
    rates, scale, offset, modulus = (.99952, .00017, .00020, .00011), 59, 73, 999983
    WAIT, CLOSED, FIRST, STRIDE = 7, 9, 41, 256

    def initialize(self):
        self.root = self.current = self.rng.choice(pegging_catalogue()[0])
        self.goal = self.rng.getrandbits(1)
        self.closed = False
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age == 0:
            word = 1 + self.goal
        elif self.closed or self.age < self.FIRST:
            word = self.CLOSED if self.closed else self.WAIT
        else:
            entry = pegging_catalogue()[1][self.current]
            score = 0 if regime == 'observation' and active else entry.values[0]
            word = 32 + self.current * self.STRIDE + score + self.STRIDE // 2
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age >= self.FIRST and not self.closed and command in OPTIONS:
            entry = pegging_catalogue()[1][self.current]
            if not entry.children or command == FAST:
                self.closed = True
            else:
                self.current = entry.children[command == REVERSE][regime == 'dynamics' and active]
        self.fault(command)

    def quality(self, regime, active):
        if not self.closed:
            return 0.
        goal = self.goal ^ int(regime == 'objective' and active)
        low, high = peg_range(self.root, regime == 'dynamics' and active, goal)
        point = pegging_catalogue()[1][self.current].values[goal]
        return self.grade * min(1., max(0., (point - low) / (high - low)))

    @classmethod
    def remember(cls, word, memory, _command, law):
        return ((word - 1) ^ int(law == 'objective')) if word in (1, 2) else memory

    @classmethod
    def expert(cls, word, goal, law):
        if word < 32:
            return KEEP
        entry = pegging_catalogue()[1][(word - 32) // cls.STRIDE]
        changed = law == 'dynamics'
        values = (entry.values[goal], *(peg_range(branch[changed], changed, goal)[1] for branch in entry.children))
        return OPTIONS[max(range(len(values)), key=values.__getitem__)]


def radiator(temperature, actuator, command, revised, forcing=0.):
    setting = int(command == SECURE) - int(command == REVERSE)
    inertia = .48 if revised else .29
    next_actuator = inertia * actuator + (1. - inertia) * setting
    if command == FAST:
        next_actuator *= .20
    dissipation = .041 * temperature * abs(temperature)**2
    remaining = (.86 if command == FAST else .92) * temperature
    next_temperature = remaining - dissipation + (.128 if revised else .142) * next_actuator + forcing
    return min(.97, max(-.97, next_temperature)), next_actuator


class RadiativeEmitter(DelayedChallenge):
    """Track changing temperature targets with radiation, a shutter and actuator lag."""

    cycles, period, first_credit = 7, 19, 8
    horizon, baseline, ceiling = cycles * period + 1, .227, .977
    rates, scale, offset, modulus = (.99952, .00017, .00021, .00010), 73, 257, 104729
    repeated, redirect = REVERSE, SECURE
    TARGET, BAND = .44, .20

    def initialize(self):
        self.goals = tuple(self.rng.getrandbits(1) for _ in range(self.cycles))
        self.load = tuple(self.rng.uniform(-.018, .018) for _ in range(self.horizon))
        self.temperature = self.rng.uniform(-.25, .25)
        self.actuator = self.points = 0.
        self.engaged = False
        self.grade = self.rng.uniform(.988, 1.)

    def observe(self, regime, active):
        cycle, phase = divmod(min(self.age, self.horizon - 2), self.period)
        temperature = min(80, max(0, round(40 * self.temperature + 40)))
        actuator = min(18, max(0, round(9 * self.actuator + 9)))
        if regime == 'observation' and active:
            actuator = 9
        word = ((temperature * 19 + actuator) * 2 + self.goals[cycle]) * self.period + phase
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        cycle, phase = divmod(self.age, self.period)
        self.temperature, self.actuator = radiator(self.temperature, self.actuator, command,
                                                    regime == 'dynamics' and active, self.load[self.age])
        self.engaged |= command in (SECURE, REVERSE)
        target = self.TARGET if self.goals[cycle] ^ (regime == 'objective' and active) else -self.TARGET
        self.points += phase >= self.first_credit and self.engaged and abs(self.temperature - target) <= self.BAND
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.points / (self.cycles * (self.period - self.first_credit))

    @classmethod
    def expert(cls, word, _memory, law):
        state, target = divmod(word // cls.period, 2)
        temperature, actuator = divmod(state, 19)
        temp, drive = (temperature - 40) / 40., (actuator - 9) / 9.
        goal = cls.TARGET if target ^ int(law == 'objective') else -cls.TARGET
        return min(OPTIONS, key=lambda command: abs(radiator(temp, drive, command, law == 'dynamics')[0] - goal))


def codeword(first, second):
    return first, second, (first + second) % 3, (first + 2 * second) % 3


CODEWORDS = tuple(codeword(first, second) for first, second in product(range(3), repeat=2))


class DelayedCodeRecovery(DelayedChallenge):
    """Correct one stochastic symbol error before committing to a newly requested field."""

    cycles, period = 6, 21
    horizon, baseline, ceiling = cycles * period + 1, .239, .989
    rates, scale, offset, modulus = (.99952, .00018, .00019, .00011), 31, 113, 509
    QUERY, CLAIM = (2, 6, 10, 14), 19
    START, WAIT, REQUEST, REPORT, MASK = 1, 7, 12, 45, 71
    permutations = (0, 1, 2, 3), (2, 0, 3, 1)

    def initialize(self):
        self.words = tuple(self.rng.choice(CODEWORDS) for _ in range(self.cycles))
        self.errors = tuple((self.rng.randrange(4), self.rng.choice((1, 2))) for _ in self.words)
        self.request = tuple(self.rng.randrange(4) for _ in self.words)
        self.delays = tuple(tuple(self.rng.randint(1, 2) for _ in self.QUERY) for _ in self.words)
        self.pending, self.correct = {}, 0
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        cycle, phase = divmod(min(self.age, self.horizon - 2), self.period)
        if phase == 0:
            word = self.START
        elif phase == self.CLAIM:
            word = self.REQUEST + self.request[cycle]
        elif self.age in self.pending:
            address, value = self.pending[self.age]
            word = self.MASK + value if regime == 'observation' and active else self.REPORT + 3 * address + value
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        cycle, phase = divmod(self.age, self.period)
        if phase in self.QUERY and command == FAST:
            address = self.QUERY.index(phase)
            column = self.permutations[regime == 'dynamics' and active][address]
            corrupt, change = self.errors[cycle]
            value = (self.words[cycle][column] + (change if column == corrupt else 0)) % 3
            self.pending[self.age + self.delays[cycle][address]] = address, value
        if phase == self.CLAIM and command in OPTIONS:
            target = (self.words[cycle][self.request[cycle]] + int(regime == 'objective' and active)) % 3
            self.correct += OPTIONS.index(command) == target
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.correct / self.cycles if self.correct >= self.cycles - 1 else 0.

    @classmethod
    def remember(cls, word, memory, _command, law):
        if word == cls.START:
            return 0, (None,) * 4
        previous, values = memory
        phase = previous + 1
        if cls.REPORT <= word < cls.REPORT + 12:
            address, value = divmod(word - cls.REPORT, 3)
        elif cls.MASK <= word < cls.MASK + 3:
            address = next(index for index, query in enumerate(cls.QUERY) if query < phase <= query + 2)
            value = word - cls.MASK
        else:
            return phase, values
        column = cls.permutations[law == 'dynamics'][address]
        return phase, values[:column] + (value,) + values[column + 1:]

    @classmethod
    def expert(cls, word, memory, law):
        phase, received = memory
        if cls.REQUEST <= word < cls.REQUEST + 4:
            best = min(CODEWORDS, key=lambda actual: sum(first is not None and first != second
                                                         for first, second in zip(received, actual, strict=True)))
            target = (best[word - cls.REQUEST] + int(law == 'objective')) % 3
            return OPTIONS[target]
        return FAST if phase in cls.QUERY else KEEP


VERTICES = 7
LINKS = tuple(combinations(range(VERTICES), 2))
COLOR_SCHEMES = np.asarray(tuple(product(range(3), repeat=VERTICES)))


@lru_cache(maxsize=1)
def graph_catalogue():
    random = Random('weighted-coloring-catalogue-after-clock-motion-seal')
    return tuple(tuple((index, random.randint(1, 5)) for index in sorted(random.sample(range(len(LINKS)), 11)))
                 for _ in range(48))


def coloring_score(graph, colors, dynamics, objective):
    array = np.asarray(colors)
    total = np.zeros(array.shape[:-1], dtype=int)
    for index, weight in graph:
        left, right = LINKS[index]
        same = array[..., left] == array[..., right]
        prefer_same = dynamics and index % 5 == 2
        total += weight * (same == prefer_same)
    preferences = np.arange(VERTICES) % 3
    total += (2 if objective else 1) * (array == (preferences + int(objective)) % 3).sum(axis=-1)
    sizes = np.stack([(array == color).sum(axis=-1) for color in range(3)])
    return total - (1 if objective else 2) * np.maximum(sizes.max(axis=0) - 3, 0)


@lru_cache(maxsize=384)
def coloring_optimum(graph, dynamics, objective):
    scores = coloring_score(graph, COLOR_SCHEMES, dynamics, objective)
    index = int(scores.argmax())
    return int(scores[index]), tuple(int(value) for value in COLOR_SCHEMES[index])


class IrreversibleGraphColoring(DelayedChallenge):
    """Assign each vertex once with weighted long-range compatibility and capacity."""

    horizon, baseline, ceiling = 121, .232, .982
    rates, scale, offset, modulus = (.99951, .00018, .00020, .00011), 37, 73, 1031
    FIRST, WAIT, CLOSED, LINK, ACTIVE = 53, 7, 9, 31, 231
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.graph = self.rng.choice(graph_catalogue())
        times = sorted(self.rng.sample(range(2, 46), len(self.graph)))
        edges = list(self.graph)
        self.rng.shuffle(edges)
        self.edges = dict(zip(times, edges, strict=True))
        self.order = list(range(VERTICES))
        self.rng.shuffle(self.order)
        self.colors = {}
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age in self.edges:
            index, weight = self.edges[self.age]
            word = self.LINK + 6 * index + weight
        elif self.age >= self.FIRST:
            word = self.ACTIVE + self.order[len(self.colors)] if len(self.colors) < VERTICES else self.CLOSED
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, command, _regime, _active):
        if self.age >= self.FIRST and len(self.colors) < VERTICES and command in OPTIONS:
            self.colors[self.order[len(self.colors)]] = OPTIONS.index(command)
        self.fault(command)

    def quality(self, regime, active):
        if len(self.colors) < VERTICES:
            return 0.
        dynamics, objective = regime == 'dynamics' and active, regime == 'objective' and active
        proposal = [self.colors[vertex] for vertex in range(VERTICES)]
        ceiling, _ = coloring_optimum(self.graph, dynamics, objective)
        loss = ceiling - coloring_score(self.graph, proposal, dynamics, objective)
        return self.grade * max(0., 1. - .06 * float(loss))

    @classmethod
    def remember(cls, word, memory, _command, _law):
        graph = () if memory is None else memory
        if cls.LINK <= word < cls.ACTIVE:
            return tuple(sorted((*graph, divmod(word - cls.LINK, 6))))
        return graph

    @classmethod
    def expert(cls, word, graph, law):
        if cls.ACTIVE <= word < cls.ACTIVE + VERTICES:
            _, chosen = coloring_optimum(graph, law == 'dynamics', law == 'objective')
            return OPTIONS[chosen[word - cls.ACTIVE]]
        return KEEP


TASKS = {NATIVE: NativePegging, RADIATIVE: RadiativeEmitter, CODING: DelayedCodeRecovery,
         COLORING: IrreversibleGraphColoring, REFUSAL: DelayedCodeRecovery}


def check_history_requirement():
    actual = CODEWORDS[6]
    for index, value in enumerate(actual):
        observed = actual[:index] + ((value + 1) % 3,) + actual[index + 1:]
        nearest = min(CODEWORDS, key=lambda word: sum(x != y for x, y in zip(word, observed, strict=True)))
        if nearest != actual:
            raise ValueError('the public code must identify all fields following a single symbol error')
    if len({word[0] for word in CODEWORDS if word[3] == actual[3]}) != 3:
        raise ValueError('a single latest symbol must leave different earlier fields compatible')

"""Previously unassessed systems with distributed and concentrated feedback."""

from itertools import combinations, product
from math import isclose
from random import Random
from statistics import mean

from wide_transfer.adaptive_evidence_transfer_runner import CONCENTRATED, DISTRIBUTED
from wide_transfer.lease_retention_tasks import COMMANDS, PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


HEDGE = 'continuous_masked_inventory_hedge'
MIGRATION = 'stochastic_cyclic_work_migration'
INTERVAL = 'stochastic_asynchronous_interval_commitment'
CUT = 'irreversible_two_view_graph_cut'
REFUSAL = 'graph_cut_without_attested_retreat'
NOMINATIONS = {HEDGE: 'observation', MIGRATION: 'dynamics', INTERVAL: 'objective', CUT: 'actions'}
MECHANISMS = {HEDGE: DISTRIBUTED, MIGRATION: DISTRIBUTED, INTERVAL: CONCENTRATED, CUT: CONCENTRATED}
OPTIONS = SECURE, FAST, REVERSE


def normalized(value, values):
    low, high = min(values), max(values)
    return (value - low) / (high - low) if high > low else 1.


class MaskedInventory(DelayedChallenge):
    """Control a continuous position using noisy, intermittently missing order flags."""

    horizon, warmup, baseline, ceiling = 133, 9, .229, .979
    rates, scale, offset, modulus = (.99948, .00021, .00019, .00012), 19, 31, 257
    orders = dict(zip(OPTIONS, (-.39, .025, .37), strict=True))

    def initialize(self):
        moving = self.rng.getrandbits(1)
        sequence = []
        for _ in range(self.horizon):
            moving ^= self.rng.random() < .17
            signal = int(moving ^ (self.rng.random() < .14))
            sequence.append((signal, self.rng.random(), self.rng.uniform(.982, 1.)))
        self.sequence = tuple(sequence)
        self.position, self.forecast, self.credit = 0., 0., 0.

    def signal(self, regime, active):
        reading, blank, _ = self.sequence[self.age]
        return 0 if blank < (.32 if regime == 'observation' and active else .19) else 1 + reading

    def observe(self, regime, active):
        return self.coded(self.signal(regime, active), regime, active)

    @staticmethod
    def belief(word, previous):
        return .74 * previous + .26 * (2 * word - 3 if word else 0.)

    @classmethod
    def transition(cls, position, signal, command, shifted):
        return (.81 if shifted else .63) * position + .14 * signal + cls.orders.get(command, 0.)

    @classmethod
    def utilities(cls, position, forecast, dynamics, objective):
        target = (-.68 if objective else .68) * forecast
        return tuple(-(cls.transition(position, forecast, command, dynamics) - target) ** 2
                     - .028 * abs(cls.orders[command]) for command in OPTIONS)

    def update(self, command, regime, active):
        shifted = regime == 'dynamics' and active
        self.forecast = self.belief(self.signal(regime, active), self.forecast)
        if self.age >= self.warmup and command in OPTIONS:
            values = self.utilities(self.position, self.forecast, shifted, regime == 'objective' and active)
            self.credit += normalized(values[OPTIONS.index(command)], values) * self.sequence[self.age][2]
        self.position = self.transition(self.position, self.forecast, command, shifted)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def remember(cls, word, memory, last, law):
        if memory is None:
            return 0., cls.belief(word, 0.)
        position, forecast = memory
        return cls.transition(position, forecast, last, law == 'dynamics'), cls.belief(word, forecast)

    @classmethod
    def expert(cls, _word, memory, law):
        values = cls.utilities(*memory, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(len(OPTIONS)), key=values.__getitem__)]


class CyclicMigration(DelayedChallenge):
    """Allocate spare service in a stochastic cyclic queue whose workload migrates."""

    horizon, warmup, baseline, ceiling = 137, 6, .224, .974
    depth = 5
    rates, scale, offset, modulus = (.99952, .00018, .00021, .00009), 23, 417, 4099
    repeated, redirect = SECURE, FAST

    def initialize(self):
        self.queues = [self.rng.randrange(1, self.depth) for _ in OPTIONS]
        self.arrivals = tuple((self.rng.randrange(4), self.rng.randrange(2), self.rng.uniform(.984, 1.))
                              for _ in range(self.horizon))
        self.credit = 0.

    def observe(self, regime, active):
        first, second, third = self.queues
        arrival = self.arrivals[self.age][0]
        packed = 4 * ((first * self.depth + second) * self.depth + third) + arrival
        return self.coded(packed, regime, active)

    @staticmethod
    def values(queues, arrival, dynamics, objective):
        step = -1 if dynamics else 1
        return tuple((1. if objective else .43) * min(2, size)
                     + (.78 if objective else -.21) * (arrival == row)
                     + .37 * queues[(row + step) % len(queues)] - .12 * size ** 2
                     for row, size in enumerate(queues))

    def update(self, command, regime, active):
        arrival, traffic, grade = self.arrivals[self.age]
        dynamics, objective = regime == 'dynamics' and active, regime == 'objective' and active
        if command in OPTIONS:
            lane = OPTIONS.index(command)
            values = self.values(self.queues, arrival, dynamics, objective)
            if self.age >= self.warmup:
                self.credit += normalized(values[lane], values) * grade
            served = min(2, self.queues[lane])
            self.queues[lane] -= served
            neighbor = (lane + (-1 if dynamics else 1)) % len(self.queues)
            self.queues[neighbor] = min(self.depth-1, self.queues[neighbor] + int(served > 0 and traffic))
        if arrival < len(self.queues):
            self.queues[arrival] = min(self.depth-1, self.queues[arrival] + 1 + traffic)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, word, _memory, law):
        packed, arrival = divmod(word, 4)
        packed, third = divmod(packed, cls.depth)
        first, second = divmod(packed, cls.depth)
        values = cls.values((first, second, third), arrival, law == 'dynamics', law == 'objective')
        return OPTIONS[max(range(len(OPTIONS)), key=values.__getitem__)]


class IntervalCommitment(DelayedChallenge):
    """Commit on sparse opportunities using the relative lengths of stochastic intervals."""

    rounds, spacing, horizon = 6, 22, 133
    baseline, ceiling = .234, .984
    rates, scale, offset, modulus = (.99946, .00019, .00023, .00012), 37, 59, 257

    def initialize(self):
        self.calendar = []
        for index in range(self.rounds):
            start = index * self.spacing + 1 + self.rng.randrange(2)
            first, second = self.rng.randint(3, 8), self.rng.randint(3, 7)
            self.calendar.append((start, first, second, self.rng.uniform(.979, 1.)))
        self.credit = 0.

    def schedule(self, regime, active):
        index = self.age // self.spacing
        if index == self.rounds:
            return 0, 0, 0, 0.
        start, first, second, grade = self.calendar[index]
        second += int(regime == 'dynamics' and active)
        stops = start, start + first, start + first + second, start + first + second + 2
        word = stops.index(self.age) + 1 if self.age in stops else 0
        return word, first, second, grade

    def observe(self, regime, active):
        word, _, _, _ = self.schedule(regime, active)
        return self.coded(word, regime, active)

    @staticmethod
    def target(first, second, dynamics, objective):
        desired = (1 + int(first > second) - int(first < second) + int(dynamics)) % len(OPTIONS)
        return len(OPTIONS) - 1 - desired if objective else desired

    def update(self, command, regime, active):
        word, first, second, grade = self.schedule(regime, active)
        if word == 4 and command in OPTIONS:
            selected = OPTIONS.index(command)
            preferred = self.target(first, second, regime == 'dynamics' and active, regime == 'objective' and active)
            self.credit += (1., .31, .04)[abs(selected - preferred)] * grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @staticmethod
    def remember(word, memory, _last, _law):
        age, first, second, third = (-1, 0, 0, 0) if memory is None else memory
        age += 1
        if word == 1:
            first = age
        elif word == 2:
            second = age
        elif word == 3:
            third = age
        return age, first, second, third

    @classmethod
    def expert(cls, word, memory, law):
        if word != 4:
            return KEEP
        _, first, second, third = memory
        return OPTIONS[cls.target(second-first, third-second, law == 'dynamics', law == 'objective')]


class TwoViewCut(DelayedChallenge):
    """Make irreversible linked choices over two stochastically revealed graphs."""

    horizon, baseline, ceiling = 143, .221, .971
    rates, scale, offset, modulus = (.99949, .00020, .00020, .00011), 29, 313, 2053
    repeated, redirect = REVERSE, SECURE
    edges = tuple(combinations(range(5), 2))
    partitions = ((0, 1), (0, 2), (1, 3))
    gates = 101, 102
    levels = 5

    def initialize(self):
        self.weights = tuple(tuple(self.rng.randint(1, self.levels) for _ in self.edges) for _ in range(2))
        self.markers = {}
        for view, weights in enumerate(self.weights):
            order = self.rng.sample(range(len(self.edges)), len(self.edges))
            for position, edge in enumerate(order):
                at = 4 + 46 * view + 4 * position + self.rng.randrange(3)
                self.markers[at] = self.levels * (len(self.edges) * view + edge) + weights[edge]
        for lower, gate in zip((101, 121), self.gates, strict=True):
            self.markers[lower + self.rng.randrange(7)] = gate
        self.choice, self.grade = [None, None], self.rng.uniform(.982, 1.)

    def observe(self, regime, active):
        return self.coded(self.markers.get(self.age, 0), regime, active)

    @classmethod
    def values(cls, weights, dynamics, objective):
        totals = []
        for view, graph in enumerate(weights):
            edges = cls.edges[::-1] if view and dynamics else cls.edges
            totals.append(tuple(sum(weight for weight, (left, right) in zip(graph, edges, strict=True)
                                    if (left in group) != (right in group)) for group in cls.partitions))
        return tuple(tuple((min(a, b) if objective else (a + b) / 2.) - (3. if dynamics else 1.) * (first == second)
                           for second, b in enumerate(totals[1])) for first, a in enumerate(totals[0]))

    def update(self, command, _regime, _active):
        marker = self.markers.get(self.age, 0)
        if marker in self.gates and command in OPTIONS:
            self.choice[self.gates.index(marker)] = OPTIONS.index(command)
        self.fault(command)

    def quality(self, regime, active):
        first, second = self.choice
        if first is None or second is None:
            return 0.
        table = self.values(self.weights, regime == 'dynamics' and active, regime == 'objective' and active)
        return self.grade * normalized(table[first][second], [value for row in table for value in row])

    @classmethod
    def remember(cls, word, memory, last, _law):
        weights, first, previous = ((0,) * (2 * len(cls.edges)), None, 0) if memory is None else memory
        if previous == cls.gates[0] and last in OPTIONS:
            first = OPTIONS.index(last)
        if 0 < word < cls.gates[0]:
            index, level = divmod(word-1, cls.levels)
            weights = (*weights[:index], level+1, *weights[index+1:])
        return weights, first, word

    @classmethod
    def expert(cls, word, memory, law):
        if word not in cls.gates:
            return KEEP
        weights, first, _ = memory
        count = len(cls.edges)
        table = cls.values((weights[:count], weights[count:]), law == 'dynamics', law == 'objective')
        if word == cls.gates[0] or first is None:
            return OPTIONS[max(range(len(OPTIONS)), key=lambda index: max(table[index]))]
        return OPTIONS[max(range(len(OPTIONS)), key=table[first].__getitem__)]


TASKS = {HEDGE: MaskedInventory, MIGRATION: CyclicMigration, INTERVAL: IntervalCommitment,
         CUT: TwoViewCut, REFUSAL: TwoViewCut}


def payout_check(design):
    for family, law in product(NOMINATIONS, REGIMES):
        gains = []
        for draw in range(32):
            seed = f'adaptive-evidence-external-payout:{family}:{law}:{draw}'
            random, task = Random(seed), TASKS[family](seed, law)
            task.reset(law, True, (0., 0.), (False, False))
            for _ in range(task.horizon - 1):
                _, payout, ended = task.step(random.choice(COMMANDS), law, True)
                if ended:
                    expected = task.baseline + PressureProcess.width * task.quality(law, True)
                    if not isclose(payout, expected, abs_tol=1e-12) or not task.baseline <= payout <= task.ceiling:
                        raise ValueError(f'invalid terminal payout for {family}, {law}')
                    gains.append((payout - task.baseline) / (design.ceiling(family, law) - task.baseline))
                    break
        graded = sum(0. < gain < 1. for gain in gains)
        if len(gains) != 32 or not graded:
            raise ValueError(f'{family}, {law} must expose stochastic graded outcomes')
        yield dict(family=family, law=law, draws=len(gains), graded=graded,
                   mean_random_gain=mean(gains), min_gain=min(gains), max_gain=max(gains))

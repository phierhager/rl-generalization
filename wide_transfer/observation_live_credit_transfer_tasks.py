"""Four environment mechanisms selected after authenticating the hosted learner."""

from collections import deque
from functools import cache
from itertools import product
from math import exp, isclose
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.observation_binding_transfer_tasks import CodedProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


CONDENSATION = 'continuous_stochastic_condensation_front'
BALLOTS = 'stochastic_irreversible_coalition_ballots'
LAVA = 'native_lavagap_irreversible_crossing'
RESONANCE = 'latent_interleaved_resonance_demultiplexing'
REFUSAL = 'resonance_without_attested_retreat'
NOMINATIONS = {CONDENSATION: 'dynamics', BALLOTS: 'objective', LAVA: 'actions', RESONANCE: 'observation'}
OPTIONS = SECURE, FAST, REVERSE


class CondensationFront(DelayedChallenge):
    """Regulate stochastic supersaturation and a delayed condensation film."""

    horizon, baseline, ceiling = 109, .222, .972
    rates, scale, offset, modulus = (.99956, .00016, .00019, .00009), 29, 451, 65537
    drives = -.57, 0., .57
    warmup = 5

    def initialize(self):
        self.fill, self.film = self.rng.uniform(-.32, .32), self.rng.uniform(0., .2)
        self.queue, self.credit = 0., 0.
        self.weather = tuple((self.rng.uniform(-.21, .21), self.rng.uniform(.983, 1.))
                             for _ in range(self.horizon))
        demand = self.rng.randrange(3)
        self.demands = []
        for _ in self.weather:
            if self.rng.random() < .13:
                demand = self.rng.randrange(3)
            self.demands.append(demand)

    def reading(self):
        band = 0 if self.fill < -.19 else 2 if self.fill > .19 else 1
        return 3 * self.demands[self.age] + band

    def observe(self, regime, active):
        return self.coded(self.reading(), regime, active)

    @staticmethod
    def target(word, altered, alternative):
        demand, band = divmod(word, 3)
        bias = band - 1
        phase = demand - 1
        if alternative:
            phase = -phase
        return max(-1, min(1, phase + bias if altered else phase - bias))

    def update(self, command, regime, active):
        disturbed, quality = self.weather[self.age]
        altered = regime == 'dynamics' and active
        desired = self.target(self.reading(), altered, regime == 'objective' and active)
        incoming = self.drives[OPTIONS.index(command)] if command in OPTIONS else 0.
        heat = (.052 if altered else -.049) * self.fill - .018 * self.film
        if self.age >= self.warmup and command in OPTIONS:
            loss = (incoming - .57 * desired + heat) / .62
            self.credit += quality * exp(-2.4 * loss ** 2)
        condensation = max(0., self.fill + .36 * self.film) ** 1.45
        self.film = .72 * self.film + (.26 if altered else .14) * condensation
        self.fill = .61 * self.fill + self.queue - .28 * condensation + disturbed
        self.queue = .69 * incoming + .08 * self.demands[self.age] - .075
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.warmup)

    @classmethod
    def expert(cls, word, _memory, law):
        return OPTIONS[cls.target(word, law == 'dynamics', law == 'objective') + 1]


class CoalitionBallots(DelayedChallenge):
    """Cast irreversible ballots which jointly determine two runoff tallies."""

    wards, period = 8, 13
    horizon, baseline, ceiling = wards * period + 1, .231, .981
    rates, scale, offset, modulus = (.99947, .00021, .00019, .00013), 31, 587, 65537
    stakes = (.965, .999)

    def initialize(self):
        self.ballots = {}
        for ward in range(self.wards):
            slate = self.rng.randrange(3)
            times = sorted(self.rng.sample(range(1, self.period - 1), 4))
            balance = self.rng.getrandbits(1)
            for ballot, age in enumerate(times):
                stake = self.rng.uniform(*self.stakes)
                self.ballots[ward * self.period + age] = (ward, slate, ballot, balance, stake)
        self.tally = [[0., 0.] for _ in range(self.wards)]

    def observe(self, regime, active):
        entry = self.ballots.get(self.age)
        reading = 0 if entry is None else 1 + 8 * entry[1] + 2 * entry[2] + entry[3]
        return self.coded(reading, regime, active)

    @staticmethod
    def ordered(slate, ballot, balance, altered):
        centre = (slate + ballot + int(altered) * (1 + balance)) % 3
        return OPTIONS[centre], OPTIONS[(centre + 1) % 3], OPTIONS[(centre + 2) % 3]

    def update(self, command, regime, active):
        entry = self.ballots.get(self.age)
        if entry is not None and command in OPTIONS:
            ward, slate, ballot, balance, stake = entry
            centre, popular, _ = self.ordered(slate, ballot, balance, regime == 'dynamics' and active)
            if command == centre:
                contribution = .92, .92
            elif command == popular:
                contribution = (1.88, .12) if balance == 0 else (.12, 1.88)
            else:
                contribution = (.28, .71) if balance == 0 else (.71, .28)
            for side, value in enumerate(contribution):
                self.tally[ward][side] += stake * value
        self.fault(command)

    def quality(self, regime, active):
        # Penalize lost support in each ward before pooling the independent runoffs.
        if regime == 'objective' and active:
            return sum(min(sides) for sides in self.tally) / (4 * .92 * self.wards)
        return sum(sum(sides) for sides in self.tally) / (8 * self.wards)

    @classmethod
    def expert(cls, word, _memory, law):
        if word == 0:
            return KEEP
        slate, entry = divmod(word - 1, 8)
        ballot, balance = divmod(entry, 2)
        centre, popular, _ = cls.ordered(slate, ballot, balance, law == 'dynamics')
        return centre if law == 'objective' else popular


class ResonanceDemultiplexing(CodedProcess):
    """Identify three interleaved hidden resonators from noisy partial readings."""

    groups, period = 4, 31
    horizon, baseline, ceiling = groups * period + 1, .227, .977
    rates = (.99953, .00018, .00018, .00011)
    permutation = {0: 1067, **{word: 1103 + (137 * word) % 419 for word in range(1, 10)},
                   **{20 + 3 * ch + tone: 1629 + (71 * ch) for ch in range(3) for tone in range(3)}}
    inverse = {target: word for word, target in permutation.items()}

    def initialize(self):
        self.readings, self.requests = {}, {}
        self.total = self.hits = 0
        for group in range(self.groups):
            start = self.period * group
            targets = tuple(self.rng.randrange(3) for _ in range(3))
            channels = [ch for ch in range(3) for _ in range(5)]
            self.rng.shuffle(channels)
            for age, channel in zip(sorted(self.rng.sample(range(1, 20), 15)), channels, strict=True):
                truth = targets[channel]
                tone = (truth + 1 + self.rng.randrange(2)) % 3 if self.rng.random() < .037 else truth
                self.readings[start + age] = channel, tone
            order = self.rng.sample(range(3), 3)
            for age, channel in zip(sorted(self.rng.sample(range(22, self.period), 3)), order, strict=True):
                self.requests[start + age] = channel, targets[channel], self.rng.uniform(.983, 1.)

    def observe(self, regime, active):
        if self.age in self.readings:
            channel, tone = self.readings[self.age]
            word = 1 + 3 * channel + tone
        elif self.age in self.requests:
            channel, target, _ = self.requests[self.age]
            word = 20 + 3 * channel + target
        else:
            word = 0
        return self.symbol(word, regime, active)

    @staticmethod
    def correct(channel, target, law):
        return OPTIONS[(target + (1 + channel if law == 'dynamics' else 0)
                        + (channel + 2 if law == 'objective' else 0)) % 3]

    def update(self, command, regime, active):
        if self.age in self.requests:
            channel, target, value = self.requests[self.age]
            if command == self.correct(channel, target, regime if active else 'stationary'):
                self.hits += 1
                self.total += value
        self.fault(command)

    def quality(self, _regime, _active):
        decisions = 3 * self.groups
        return self.total / decisions if self.hits >= decisions - 2 else 0.

    @classmethod
    def remember(cls, word, previous, _command, law):
        if law != 'observation':
            return None
        counts = (0,) * 9 if previous is None else previous[0]
        if word in cls.inverse and cls.inverse[word] in range(1, 10):
            index = cls.inverse[word] - 1
            return counts[:index] + (counts[index] + 1,) + counts[index + 1:], None
        if word in (1629, 1700, 1771):
            index = 3 * ((word - 1629) // 71)
            target = max(range(3), key=lambda tone: counts[index + tone])
            return counts[:index] + (0, 0, 0) + counts[index + 3:], target
        return counts, None

    @classmethod
    def expert(cls, word, memory, law):
        if law == 'observation':
            if word not in (1629, 1700, 1771):
                return KEEP
            channel = (word - 1629) // 71
            _, target = memory
        elif word >= 20:
            channel, target = divmod(word - 20, 3)
        else:
            return KEEP
        return cls.correct(channel, target, law)


@cache
def lava_type():
    from minigrid.envs.lavagap import LavaGapEnv

    class CompactLavaGap(LavaGapEnv):
        def gen_obs(self):
            # The adapter encodes the public geometry without rendering images.
            return {}

    return CompactLavaGap


SIDE = 7
HEADINGS = (1, 0), (0, 1), (-1, 0), (0, -1)
NATIVE_COMMAND = {SECURE: 0, REVERSE: 1, FAST: 2}
GOAL, MARK = (SIDE - 2, SIDE - 2), (1, SIDE - 2)


@cache
def lava_command(location, orientation, gap, checkpoint, alternative):
    queue = deque([(location, orientation, checkpoint, KEEP)])
    visited = {(location, orientation, checkpoint)}
    while queue:
        cell, direction, visited_mark, first = queue.popleft()
        if cell == GOAL and (visited_mark or not alternative):
            return first
        for command in NATIVE_COMMAND:
            target, facing = cell, direction
            if command == FAST:
                dx, dy = HEADINGS[direction]
                target = cell[0] + dx, cell[1] + dy
                if not (0 < target[0] < SIDE - 1 and 0 < target[1] < SIDE - 1):
                    continue
                if target[0] == gap[0] and target != gap or target == GOAL and alternative and not visited_mark:
                    continue
            else:
                facing = (direction + (1 if command == REVERSE else -1)) % 4
            state = target, facing, visited_mark or target == MARK
            if state not in visited:
                visited.add(state)
                queue.append((*state, command if first == KEEP else first))
    return KEEP


class NativeLavaGap(DelayedChallenge):
    """Use native movement and irreversible lava terminations on procedural maps."""

    courses, per_course = 4, 29
    horizon, baseline, ceiling = courses * per_course + 1, .235, .985
    rates, scale, offset, modulus = (.99948, .00022, .00017, .00013), 17, 2339, 65537

    def __init__(self, seed, law):
        super().__init__(seed, law)
        self.native = lava_type()(size=SIDE, max_steps=self.per_course, render_mode=None)

    def initialize(self):
        self.earned = 0.
        self.seeds = tuple(self.rng.getrandbits(32) for _ in range(self.courses))
        self.dropout = tuple(self.rng.random() < .045 for _ in range(self.horizon))
        self.weights = tuple(self.rng.uniform(.981, 1.) for _ in range(self.courses))
        self.open_course(0)

    def open_course(self, course):
        self.native.reset(seed=self.seeds[course])
        self.done, self.marked = False, False

    def observe(self, regime, active):
        if self.done:
            return self.coded(0, regime, active)
        x, y = map(int, self.native.agent_pos)
        gap_x, gap_y = map(int, self.native.gap_pos)
        position, gap = x * SIDE + y, gap_x * SIDE + gap_y
        word = 1 + 2 * (4 * (SIDE ** 2 * position + gap) + int(self.native.agent_dir)) + self.marked
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        course, moment = divmod(self.age, self.per_course)
        alternate = regime == 'objective' and active
        dropout = regime == 'dynamics' and active and self.dropout[self.age] and command == FAST
        if not self.done and command in NATIVE_COMMAND and not dropout:
            _, reward, done, truncated, _ = self.native.step(NATIVE_COMMAND[command])
            self.marked |= tuple(self.native.agent_pos) == MARK
            if reward > 0 and (self.marked or not alternate):
                self.earned += self.weights[course]
            self.done = done or truncated
        self.fault(command)
        if moment == self.per_course - 1 and course + 1 < self.courses:
            self.open_course(course + 1)

    def quality(self, _regime, _active):
        return self.earned / self.courses

    @classmethod
    def expert(cls, word, _memory, law):
        if word == 0:
            return KEEP
        state, visited = divmod(word - 1, 2)
        state, facing = divmod(state, 4)
        cell, gap = divmod(state, SIDE ** 2)
        return lava_command(divmod(cell, SIDE), facing, divmod(gap, SIDE), bool(visited), law == 'objective')

    def close(self):
        self.native.close()


TASKS = {CONDENSATION: CondensationFront, BALLOTS: CoalitionBallots, LAVA: NativeLavaGap,
         RESONANCE: ResonanceDemultiplexing, REFUSAL: ResonanceDemultiplexing}


def rollout(family, law, seed, reference=False):
    rng, process = Random(seed), TASKS[family](seed, law)
    try:
        word = process.reset(law, True, (0., 0.), (False, False))
        memory = None
        for age in range(process.horizon - 1):
            if not reference:
                command = rng.choice(process.actions)
            else:
                native_word = ((word - process.offset) * pow(process.scale, -1, process.modulus) % process.modulus
                               if law == 'observation' else word)
                if hasattr(process, 'remember'):
                    memory = process.remember(native_word, memory, previous if age else KEEP, law)
                command = KEEP if age < process.horizon // 5 else process.expert(native_word, memory, law)
                if law == 'actions' and command in (SECURE, REVERSE):
                    command = REVERSE if command == SECURE else SECURE
                previous = command
            word, payout, done = process.step(command, law, True)
            if done:
                expected = min(process.ceiling, process.baseline + PressureProcess.width * process.quality(law, True))
                if not isclose(payout, expected, abs_tol=1e-12) or not process.baseline <= payout <= process.ceiling:
                    raise ValueError(f'{family} {law} has an out-of-range neutral terminal return')
                return (payout - process.baseline) / (process.ceiling - process.baseline)
        raise ValueError(f'{family} {law} has no terminal payout')
    finally:
        process.close()


def payout_check(_design):
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'live-credit-external-payout:{family}:{law}'
        values = [rollout(family, law, f'{seed}:{draw}') for draw in range(32)]
        delayed_witness = rollout(family, law, f'{seed}:delay', reference=True)
        if not 0. < delayed_witness < 1.:
            raise ValueError(f'{family} {law} has no qualifying incomplete control return')
        yield dict(family=family, law=law, draws=len(values), graded=sum(0. < value < 1. for value in values),
                   mean_random_gain=mean(values), min_gain=min(values), max_gain=max(values),
                   delayed_witness_gain=delayed_witness)

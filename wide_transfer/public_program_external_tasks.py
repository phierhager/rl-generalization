"""Mechanisms selected after authenticating the checked-program learner seal."""

from collections import deque
from functools import lru_cache
from math import sin

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


SOCCER, SLOSH, BASIS, LINEAGE, REFUSAL = (
    'native_markov_soccer_lanes', 'nonlinear_slosh_capture', 'streamed_matroid_basis_selection',
    'stochastic_lineage_screening', 'lineage_screening_unprotected',
)
NOMINATIONS = {SOCCER: 'objective', SLOSH: 'dynamics', BASIS: 'actions', LINEAGE: 'observation'}


@lru_cache(maxsize=16)
def pitch(start, opponent):
    import pyspiel

    board = [list('.....') for _ in range(4)]
    board[1][1] = board[2][1] = 'O'
    board[start][0] = 'A'
    board[opponent][3] = 'B'
    grid = '\n'.join(''.join(row) for row in board)
    return pyspiel.load_game('markov_soccer', {'grid': grid, 'horizon': 38})


@lru_cache(maxsize=512)
def soccer_path(position, target, avoided):
    pending = deque([(position, KEEP)])
    visited = {position}
    while pending:
        here, first = pending.popleft()
        if here == target:
            return first
        row, col = divmod(here, 5)
        neighbors = ((5 * (3 - row) + col, FAST), (here + 1, SECURE), (here - 1, REVERSE))
        for there, command in neighbors:
            if there in visited or there in avoided or not 5 <= there < 15:
                continue
            if command != FAST and there // 5 != row:
                continue
            pending.append((there, command if first == KEEP else first))
            visited.add(there)
    return KEEP


class NativeLaneSoccer(DelayedChallenge):
    """Control native stochastic possessions under a changing scoring lane."""

    rounds, period = 3, 31
    horizon, baseline, ceiling = rounds * period + 1, .217, .967
    rates, scale, offset, modulus = (.99952, .00019, .00020, .00009), 43, 103, 17749
    FIELD, SHOT = 32, 9500

    def initialize(self):
        self.wants = tuple(self.rng.randrange(1, 3) for _ in range(self.rounds))
        self.origins = tuple((self.rng.randrange(1, 3), self.rng.randrange(1, 3)) for _ in range(self.rounds))
        self.credit, self.grade = 0., self.rng.uniform(.987, 1.)
        self.new_possession(0)

    def chance(self):
        actions, probabilities = zip(*self.native.chance_outcomes(), strict=True)
        self.native.apply_action(self.rng.choices(actions, weights=probabilities)[0])

    def new_possession(self, index):
        self.native = pitch(*self.origins[index]).new_initial_state()
        self.chance()
        self.cache_ball()

    def cache_ball(self):
        if self.native.is_terminal():
            return
        board = ''.join(self.native.observation_string(0).splitlines())
        player = board.index('a') if 'a' in board else board.index('A')
        opponent = board.index('b') if 'b' in board else board.index('B')
        ball = board.index('O') if 'O' in board else (20 if 'A' in board else 21)
        self.player, self.opponent, self.ball = player, opponent, ball

    def observe(self, regime, active):
        block, tick = divmod(self.age, self.period)
        reading = 0
        if block < self.rounds:
            if tick == 0:
                reading = self.wants[block]
            elif self.native.is_terminal():
                reading = self.SHOT
            else:
                opponent = 5 * (self.opponent // 5) + 3 if regime == 'observation' and active else self.opponent
                reading = self.FIELD + (self.player * 20 + opponent) * 22 + self.ball
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, tick = divmod(self.age, self.period)
        if tick == 0 and block:
            self.new_possession(block)
        if not self.native.is_terminal():
            row, _ = divmod(self.player, 5)
            _, defender = divmod(self.opponent, 5)
            move = {KEEP: 4, SECURE: 3, REVERSE: 2, FAST: 1 if row == 1 else 0}.get(command, 4)
            patrol = regime == 'dynamics' and active and self.rng.random() < .78
            reply = (2 if defender == 3 else 3) if patrol else 4
            self.native.apply_actions([move, reply])
            self.chance()
            if self.native.is_terminal() and self.native.returns()[0] == 1.:
                desired = 3 - self.wants[block] if regime == 'objective' and active else self.wants[block]
                self.credit += self.grade * (row == desired)
            self.cache_ball()
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, lane, _command, law):
        if reading in (1, 2):
            return 3 - reading if law == 'objective' else reading
        return lane

    @classmethod
    def expert(cls, reading, lane, _law):
        if not cls.FIELD <= reading < cls.SHOT or lane is None:
            return KEEP
        actors, ball = divmod(reading - cls.FIELD, 22)
        player, opponent = divmod(actors, 20)
        target = ball if ball < 20 else 5 * lane + 4
        avoided = (5 * (opponent // 5) + 2, 5 * (opponent // 5) + 3)
        if player == target and ball == 20:
            return SECURE
        return soccer_path(player, target, avoided)


def coast(position, speed, command, revised, wind=0.):
    retention, strength = (.86, .090) if revised else (.76, .103)
    thrust = int(command == REVERSE) - int(command == SECURE)
    velocity = retention * speed - .041 * sin(2.3 * position) + strength * thrust + wind
    return position + velocity, velocity


class SloshCapture(DelayedChallenge):
    """Trap a fluid crest only when position and residual speed both fit the baffle."""

    rounds, period = 4, 29
    horizon, baseline, ceiling = rounds * period + 1, .225, .975
    rates, scale, offset, modulus = (.99951, .00020, .00020, .00009), 47, 149, 65521
    BODY, STOP, BINS, UNIT = 16, 16900, 129, 64
    TARGETS = (-.54, -.31, .31, .54)

    def initialize(self):
        self.wanted = tuple(self.rng.randrange(len(self.TARGETS)) for _ in range(self.rounds))
        self.starts = tuple((self.rng.uniform(-.19, .19), self.rng.uniform(-.054, .054)) for _ in range(self.rounds))
        self.wind = tuple(self.rng.uniform(-.011, .011) for _ in range(self.horizon))
        self.position, self.speed = self.starts[0]
        self.locked, self.credit, self.grade = False, 0., self.rng.uniform(.987, 1.)

    @classmethod
    def bin(cls, value):
        return max(0, min(cls.BINS - 1, round(value * cls.UNIT) + cls.UNIT))

    def observe(self, regime, active):
        block, tick = divmod(self.age, self.period)
        reading = 0
        if block < self.rounds:
            if tick == 0:
                reading = 1 + self.wanted[block]
            elif self.locked:
                reading = self.STOP
            else:
                measured = 0. if regime == 'observation' and active else self.speed
                reading = self.BODY + self.BINS * self.bin(self.position) + self.bin(measured)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, tick = divmod(self.age, self.period)
        if tick == 0:
            self.position, self.speed = self.starts[block]
            self.locked = False
        elif not self.locked:
            if command == FAST:
                demand = self.TARGETS[self.wanted[block]] * (-1 if regime == 'objective' and active else 1)
                loss = 3.5 * max(0., abs(self.position - demand) - .079) + 3.7 * max(0., abs(self.speed) - .089)
                self.credit += self.grade * max(0., 1. - loss)
                self.locked = True
            else:
                self.position, self.speed = coast(self.position, self.speed, command, regime == 'dynamics' and active,
                                                  self.wind[self.age])
                self.locked = abs(self.position) > .96
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, _command, law):
        if 1 <= reading <= len(cls.TARGETS):
            target = cls.TARGETS[reading - 1] * (-1 if law == 'objective' else 1)
            return target, None, 0.
        if cls.BODY <= reading < cls.STOP and memory is not None:
            position, measured = ((value - cls.UNIT) / cls.UNIT for value in divmod(reading - cls.BODY, cls.BINS))
            target, last, _ = memory
            speed = position - last if law == 'observation' and last is not None else measured
            return target, position, speed
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if not cls.BODY <= reading < cls.STOP or memory is None:
            return KEEP
        target, position, speed = memory
        if abs(position - target) <= .066 and abs(speed) <= .067:
            return FAST
        goal_speed = max(-.22, min(.22, .55 * (target - position)))
        return min((KEEP, *DRIVE), key=lambda action: abs(coast(position, speed, action, law == 'dynamics')[1] - goal_speed))


def basis(row_entries, reverse):
    pivots, selected = {}, set()
    for index, vector, weight in sorted(row_entries, key=lambda item: ((-1 if reverse else 1) * item[2], item[0])):
        while vector and vector.bit_length() in pivots:
            vector ^= pivots[vector.bit_length()]
        if vector:
            pivots[vector.bit_length()] = vector
            selected.add(index)
    return frozenset(selected)


class StreamedBasis(DelayedChallenge):
    """Install a minimum-cost independent basis for a freshly observed binary matroid."""

    items, dimensions, rounds, period = 8, 4, 4, 26
    horizon, baseline, ceiling = rounds * period + 1, .231, .981
    rates, scale, offset, modulus = (.99951, .00019, .00019, .00011), 43, 117, 2591
    OFFER, CHOICE, IDLE = 17, 780, 812

    def initialize(self):
        self.lists, self.orders = [], []
        for _ in range(self.rounds):
            vectors = [1 << index for index in range(self.dimensions)] + [self.rng.randrange(1, 16) for _ in range(4)]
            self.rng.shuffle(vectors)
            self.lists.append(tuple((i, word, self.rng.randrange(1, 6)) for i, word in enumerate(vectors)))
            self.orders.append(self.rng.sample(range(self.items), self.items))
        self.selected, self.credit = set(), 0
        self.grade = self.rng.uniform(.985, 1.)

    @staticmethod
    def projection(entries, altered):
        return tuple((index, vector & 7 if altered else vector, weight) for index, vector, weight in entries)

    def observe(self, regime, active):
        block, tick = divmod(self.age, self.period)
        reading = self.IDLE
        if block < self.rounds:
            if tick == 0:
                reading = 0
            elif 2 <= tick < 2 + self.items:
                which, vector, cost = self.projection(self.lists[block], regime == 'dynamics' and active)[tick - 2]
                reading = self.OFFER + 80 * which + 5 * vector + cost - 1
            elif 14 <= tick < 14 + self.items:
                reading = self.CHOICE + self.orders[block][tick - 14]
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, tick = divmod(self.age, self.period)
        if tick == 0:
            self.selected = set()
        elif 14 <= tick < 14 + self.items:
            if command == REVERSE:
                self.selected.add(self.orders[block][tick - 14])
            elif command != SECURE:
                self.selected.add(-1)
        elif tick == 23:
            entries = self.projection(self.lists[block], regime == 'dynamics' and active)
            maximize = regime == 'objective' and active
            optimal = basis(entries, maximize)
            chosen = tuple(item for item in entries if item[0] in self.selected)
            full_rank = len(basis(chosen, maximize)) == len(optimal) == len(self.selected)
            self.credit += full_rank and sum(w for _, _, w in chosen) == sum(w for index, _, w in entries if index in optimal)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade if self.credit == self.rounds else 0.

    @classmethod
    def remember(cls, reading, memory, _command, law):
        if reading == 0 or memory is None:
            return (), frozenset()
        entries, selected = memory
        if cls.OFFER <= reading < cls.OFFER + 80 * cls.items:
            index, packed = divmod(reading - cls.OFFER, 80)
            vector, weight = divmod(packed, 5)
            entries = (*entries, (index, vector, weight + 1))
            if len(entries) == cls.items:
                selected = basis(entries, law == 'objective')
        return entries, selected

    @classmethod
    def expert(cls, reading, memory, _law):
        return DRIVE[(reading - cls.CHOICE) in memory[1]] if cls.CHOICE <= reading < cls.CHOICE + cls.items else KEEP


class LineageScreen(DelayedChallenge):
    """Select a growing lineage using assays that share noise within sibling groups."""

    rounds, period, commit = 4, 28, 23
    horizon, baseline, ceiling = rounds * period + 1, .224, .974
    rates, scale, offset, modulus = (.99952, .00020, .00019, .00009), 31, 83, 1193
    VISIT, CHOOSE, IDLE = 16, 104, 113
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.goals = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.polarities = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.origins = tuple(tuple(self.rng.sample((0, 0, 0, 1, 1, 1), 6)) for _ in range(self.rounds))
        self.sibling_counts = tuple(tuple(self.rng.randrange(1, 4) for _ in range(6)) for _ in range(self.rounds))
        self.noise = tuple(tuple(self.rng.random() for _ in range(6)) for _ in range(self.rounds))
        self.stock = [0, 0]
        self.report, self.report_group, self.credit, self.grade = 0, None, 0., self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        block, tick = divmod(self.age, self.period)
        reading = self.IDLE
        if block < self.rounds:
            if tick == 0:
                reading = 1 + self.goals[block]
            elif 1 <= tick <= 18:
                group, child = divmod(tick - 1, 3)
                root = self.origins[block][group]
                masked = regime == 'observation' and active
                report = self.report if self.report_group == group and not (masked and group == 0) else 0
                reading = self.VISIT + 12 * group + 3 * root + report
                if child == 2 and not masked and self.sibling_counts[block][group] == 3:
                    reading += 6
            elif tick == self.commit:
                reading = self.CHOOSE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, tick = divmod(self.age, self.period)
        self.report = 0
        self.report_group = None
        if tick == 0:
            self.stock = [0, 0]
        elif 1 <= tick <= 18:
            group = (tick - 1) // 3
            lineage = self.origins[block][group]
            if command == FAST:
                rate = .077 if regime == 'dynamics' and active else .038
                self.report = 1 + (self.polarities[block] ^ lineage ^ (self.noise[block][group] < rate))
                self.report_group = group
            elif command == DRIVE[lineage]:
                self.stock[lineage] += self.sibling_counts[block][group]
        if tick == self.commit and command in DRIVE:
            lineage = DRIVE.index(command)
            goal = self.goals[block] ^ (regime == 'objective' and active)
            if self.stock[lineage] >= 2 and (self.polarities[block] ^ lineage) == goal:
                self.credit += self.grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, last, _law):
        if reading in (1, 2) or memory is None:
            return reading - 1, (), 0
        goal, observed, clock = memory
        if last == FAST and cls.VISIT <= reading < cls.CHOOSE:
            group, word = divmod(reading - cls.VISIT, 12)
            root, reply = divmod(word % 6, 3)
            if reply:
                observed = (*observed, (group, root ^ (reply - 1)))
        return goal, tuple(dict(observed).items()), clock + 1

    @classmethod
    def expert(cls, reading, memory, law):
        goal, observed, tick = memory
        if cls.VISIT <= reading < cls.CHOOSE:
            if (tick - 1) % 3 == 0:
                return FAST
            return DRIVE[((reading - cls.VISIT) % 12) % 6 // 3]
        if reading == cls.CHOOSE and observed:
            parent = 2 * sum(bit for _, bit in observed) >= len(observed)
            return DRIVE[parent ^ goal ^ (law == 'objective')]
        return KEEP


TASKS = {SOCCER: NativeLaneSoccer, SLOSH: SloshCapture, BASIS: StreamedBasis,
         LINEAGE: LineageScreen, REFUSAL: LineageScreen}

"""Later-selected first-passage, chip-firing, manipulation and sequence mechanisms."""

from collections import deque
from functools import cache, lru_cache
from itertools import product
from math import isclose
from random import Random
from statistics import mean

from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


PASSAGE = 'continuous_stochastic_first_passage_restart'
CHIPS = 'irreversible_budgeted_chip_firing'
RETRIEVAL = 'native_unlock_pickup_manipulation'
MOTIF = 'latent_irregular_order_motif_commitments'
REFUSAL = 'motif_commitment_without_attested_retreat'
NOMINATIONS = {PASSAGE: 'dynamics', CHIPS: 'objective', RETRIEVAL: 'actions', MOTIF: 'observation'}
ACT = SECURE, FAST, REVERSE


class FirstPassageRestart(DelayedChallenge):
    """Use costly resets to escape a metastable well in a stochastic continuous process."""

    rounds, span = 6, 17
    horizon, baseline, ceiling = rounds * span + 1, .226, .976
    rates, scale, offset, modulus = (.99951, .00022, .00017, .00010), 53, 331, 65537
    drive = {SECURE: .29, REVERSE: -.29}
    target, trap = .91, -.51

    def initialize(self):
        self.initial = tuple((self.rng.uniform(-.88, .19), self.rng.choice((-1, 1))) for _ in range(self.rounds))
        self.noise = tuple(self.rng.uniform(-.075, .075) for _ in range(self.horizon))
        self.wind = tuple(self.rng.choice((-.065, .065)) for _ in range(self.horizon))
        self.value = 0.
        self.open_round(0)

    def open_round(self, index):
        self.x, self.sign = self.initial[index]
        self.x *= self.sign
        self.stall, self.done = 0, False

    def observe(self, regime, active):
        band = 0 if self.x < -self.target else min(19, max(0, int(10 * (self.x + 1.))))
        word = 1 + band + 20 * (self.sign > 0) + 40 * (self.wind[self.age] > 0) + 80 * self.done + 160 * bool(self.stall)
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        cycle, phase = divmod(self.age, self.span)
        reversed_goal = regime == 'objective' and active
        goal = -self.sign if reversed_goal else self.sign
        shifted = regime == 'dynamics' and active
        stuck = self.x * goal < self.trap
        if not self.done and command == FAST and not self.stall:
            self.x, self.stall = -.08 * goal, 2 if shifted else 1
        elif not self.done and self.stall:
            self.stall -= 1
        elif not self.done and command in self.drive:
            drift = self.wind[self.age] * (1.4 if shifted else 1.)
            drive = self.drive[command] * (.16 if stuck else .82 if shifted else 1.)
            drag = (.065 if shifted else .038) * self.x ** 3
            self.x = max(-1.2, min(1.2, self.x + drift + drive - drag + self.noise[self.age]))
            if self.x * goal >= self.target:
                self.done = True
                self.value += .995 - .001 * phase
        self.fault(command)
        if phase == self.span - 1 and cycle + 1 < self.rounds:
            self.open_round(cycle + 1)

    def quality(self, _regime, _active):
        return self.value / self.rounds

    @classmethod
    def expert(cls, word, _memory, law):
        status, band = divmod(word - 1, 20)
        if status >= 4:
            return KEEP
        sign = 1 if (status & 1) ^ (law == 'objective') else -1
        if (band - 9.5) * sign < -4:
            return FAST
        return SECURE if sign > 0 else REVERSE


def chip_move(state, site, altered, alternate):
    counts = list(state)
    if counts[site] < 2:
        return state, 0
    counts[site] -= 2
    ahead = site + (2 if altered and site == 0 else 1)
    if ahead < len(counts):
        counts[ahead] += 1
    reward = (1, 1, 4)[site] if not alternate else (4, 1, 1)[site]
    return tuple(counts), reward


@cache
def chip_plan(state, remaining, altered, alternate):
    if not remaining or max(state) < 2:
        return 0, KEEP
    options = []
    for site, command in enumerate(ACT):
        after, value = chip_move(state, site, altered, alternate)
        if value:
            options.append((value + chip_plan(after, remaining - 1, altered, alternate)[0], command))
    return max(options)


class BudgetedChipFiring(DelayedChallenge):
    """Choose where to spend a scarce number of irreversible directed firings."""

    opportunities, span = 7, 13
    horizon, baseline, ceiling = opportunities * span + 1, .239, .989
    rates, scale, offset, modulus = (.99949, .00020, .00019, .00012), 23, 487, 65537
    radix = 12

    def initialize(self):
        self.inputs = tuple((tuple(self.rng.randrange(2, 6) for _ in ACT), self.rng.randrange(3, 6),
                             self.rng.uniform(.981, 1.)) for _ in range(self.opportunities))
        self.value = 0.
        self.open_round(0)

    def open_round(self, round_index):
        self.initial, self.quota, self.weight = self.inputs[round_index]
        self.state, self.left, self.credit = self.initial, self.quota, 0

    def observe(self, regime, active):
        a, b, c = self.state
        return self.coded(((a * self.radix + b) * self.radix + c) * 6 + self.left, regime, active)

    def update(self, command, regime, active):
        round_index, moment = divmod(self.age, self.span)
        altered = regime == 'dynamics' and active
        alternate = regime == 'objective' and active
        if self.left and command in ACT:
            self.state, value = chip_move(self.state, ACT.index(command), altered, alternate)
            self.left -= 1
            self.credit += value
        if moment == self.span - 1:
            bound = chip_plan(self.initial, self.quota, altered, alternate)[0]
            self.value += self.weight * min(1., self.credit / bound)
            if round_index + 1 < self.opportunities:
                self.open_round(round_index + 1)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.value / self.opportunities

    @classmethod
    def expert(cls, word, _memory, law):
        word, remaining = divmod(word, 6)
        word, c = divmod(word, cls.radix)
        a, b = divmod(word, cls.radix)
        return chip_plan((a, b, c), remaining, law == 'dynamics', law == 'objective')[1]


@cache
def unlock_type():
    from minigrid.envs.unlockpickup import UnlockPickupEnv

    class CompactUnlockPickup(UnlockPickupEnv):
        def gen_obs(self):
            return {}

    return CompactUnlockPickup


WIDTH, HEIGHT = 11, 6
CELLS = WIDTH * HEIGHT
ABSENT = CELLS
HEADINGS = (1, 0), (0, 1), (-1, 0), (0, -1)
NATIVE_TURN = {SECURE: 0, REVERSE: 1}


def front(square, heading):
    x, y = square % WIDTH, square // WIDTH
    dx, dy = HEADINGS[heading]
    return x + dx + WIDTH * (y + dy)


def walkable(square, door, opened, key, box):
    if square in (key, box):
        return False
    if square == door:
        return opened
    x, y = square % WIDTH, square // WIDTH
    return 0 < x < WIDTH - 1 and 0 < y < HEIGHT - 1 and x != 5


@lru_cache(maxsize=32768)
def retrieval_plan(square, heading, door, opened, key, box, carries, marked, alternate):
    if opened and carries:
        # Dropping the key leaves the doorway clear so the agent can carry the box later.
        empty = [turn for turn in range(4) if walkable(front(square, turn), door, opened, key, box)
                 and front(square, turn) != door]
        if heading in empty:
            return FAST
        if empty:
            return REVERSE if (heading + 1) % 4 in empty else SECURE
        return KEEP
    target = key if not opened and not carries else door if not opened else box
    approach_mark = opened and alternate and not marked
    pending = deque([(square, heading, KEEP)])
    visited = {(square, heading)}
    while pending:
        position, facing, first = pending.popleft()
        next_square = front(position, facing)
        if (approach_mark and position % WIDTH == 1 or not approach_mark and next_square == target):
            return FAST if first == KEEP else first
        for command, state in ((SECURE, (position, (facing - 1) % 4)),
                               (REVERSE, (position, (facing + 1) % 4)),
                               (FAST, (next_square, facing))):
            if command == FAST and not walkable(next_square, door, opened, key, box):
                continue
            if state not in visited:
                visited.add(state)
                pending.append((*state, command if first == KEEP else first))
    return KEEP


class NativeUnlockPickup(DelayedChallenge):
    """Open a procedurally placed native door and retrieve an object with one carrying slot."""

    courses, span = 2, 54
    horizon, baseline, ceiling = courses * span + 1, .232, .982
    rates, scale, offset, modulus = (.99945, .00022, .00021, .00012), 37, 1271, 2147483647

    def __init__(self, seed, law):
        super().__init__(seed, law)
        self.native = unlock_type()(max_steps=self.span, render_mode=None)

    @staticmethod
    def cell(coordinate):
        return int(coordinate[0]) + WIDTH * int(coordinate[1])

    def initialize(self):
        self.seeds = tuple(self.rng.getrandbits(32) for _ in range(self.courses))
        self.slip = tuple(self.rng.random() < .045 for _ in range(self.horizon))
        self.grade = tuple(self.rng.uniform(.983, 1.) for _ in range(self.courses))
        self.value = 0.
        self.open_course(0)

    def open_course(self, course):
        self.native.reset(seed=self.seeds[course])
        self.done = self.marked = False
        self.door_cell = next(i for i, obj in enumerate(self.native.grid.grid) if obj and obj.type == 'door')
        self.key_cell = next(i for i, obj in enumerate(self.native.grid.grid) if obj and obj.type == 'key')
        self.box_cell = next(i for i, obj in enumerate(self.native.grid.grid) if obj and obj.type == 'box')

    def observe(self, regime, active):
        if self.done:
            return self.coded(0, regime, active)
        square = self.cell(self.native.agent_pos)
        door = self.native.grid.grid[self.door_cell]
        flags = door.is_open + 2 * (self.native.carrying is not None) + 4 * self.marked
        packed = ((square * CELLS + self.door_cell) * (CELLS + 1) + self.key_cell) * CELLS + self.box_cell
        return self.coded(1 + (4 * packed + int(self.native.agent_dir)) * 8 + flags, regime, active)

    def native_command(self, command):
        if command in NATIVE_TURN:
            return NATIVE_TURN[command]
        obj = self.native.grid.get(*self.native.front_pos)
        opened = self.native.grid.grid[self.door_cell].is_open
        carrying = self.native.carrying is not None
        if obj and (obj.type == 'key' and not opened or obj.type == 'box') and not carrying:
            return self.native.actions.pickup
        if obj and obj.type == 'door' and not opened:
            return self.native.actions.toggle
        if not obj and carrying and opened:
            return self.native.actions.drop
        return self.native.actions.forward

    def update(self, command, regime, active):
        course, moment = divmod(self.age, self.span)
        if not self.done and command != KEEP and not (regime == 'dynamics' and active and self.slip[self.age]):
            move = self.native_command(command)
            _, reward, done, truncated, _ = self.native.step(move)
            self.marked = self.marked or bool(self.native.agent_pos[0] == 1)
            if move == self.native.actions.pickup and self.native.carrying and self.native.carrying.type == 'key':
                self.key_cell = ABSENT
            if move == self.native.actions.drop and self.native.carrying is None:
                self.key_cell = self.cell(self.native.front_pos)
            if reward > 0 and (self.marked or not (regime == 'objective' and active)):
                self.value += self.grade[course]
            self.done = done or truncated
        self.fault(command)
        if moment == self.span - 1 and course + 1 < self.courses:
            self.open_course(course + 1)

    def quality(self, _regime, _active):
        return self.value / self.courses

    @classmethod
    def expert(cls, word, _memory, law):
        if not word:
            return KEEP
        packed, flags = divmod(word - 1, 8)
        packed, heading = divmod(packed, 4)
        packed, box = divmod(packed, CELLS)
        packed, key = divmod(packed, CELLS + 1)
        square, door = divmod(packed, CELLS)
        return retrieval_plan(square, heading, door, bool(flags & 1), key, box, bool(flags & 2),
                              bool(flags & 4), law == 'objective')

    def close(self):
        self.native.close()


class IrregularOrderMotifs(DelayedChallenge):
    """Recover a latent tag from the order of reports with identical marginal counts."""

    windows, horizon, baseline, ceiling = 8, 109, .234, .984
    rates, scale, offset, modulus = (.99944, .00019, .00025, .00012), 31, 2311, 65537
    begin, decide, idle = 9, 10, 0

    def initialize(self):
        start = 0
        self.readings = {}
        self.targets = {}
        for _ in range(self.windows):
            tag = self.rng.randrange(3)
            start += self.rng.randrange(1, 4)
            self.readings[start] = self.begin
            times = sorted(self.rng.sample(range(start + 1, start + 8), 4))
            self.readings[times[0]] = 5 + self.rng.getrandbits(1)
            for index, clock in enumerate(times[1:]):
                self.readings[clock] = 1 + (tag + index) % 3
            query = start + 8
            self.readings[query] = self.decide
            self.targets[query] = tag, self.rng.uniform(.974, 1.)
            start = query
        self.correct, self.value = 0, 0.

    def observe(self, regime, active):
        word = self.readings.get(self.age, self.idle)
        if regime == 'dynamics' and active and 1 <= word <= 3:
            word = 1 + word % 3
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age in self.targets:
            tag, value = self.targets[self.age]
            goal = (tag + (regime == 'objective' and active)) % 3
            if command == ACT[goal]:
                self.correct += 1
                self.value += value
        self.fault(command)

    def quality(self, _regime, _active):
        return self.value / self.windows if self.correct >= self.windows - 1 else 0.

    @classmethod
    def remember(cls, word, memory, _previous, law):
        if word == cls.begin:
            return None
        if 1 <= word <= 3 and memory is None:
            return (word - 1 - (law == 'dynamics')) % 3
        return memory

    @classmethod
    def expert(cls, word, memory, law):
        if word == cls.decide and memory is not None:
            return ACT[(memory + (law == 'objective')) % 3]
        return KEEP


TASKS = {PASSAGE: FirstPassageRestart, CHIPS: BudgetedChipFiring, RETRIEVAL: NativeUnlockPickup,
         MOTIF: IrregularOrderMotifs, REFUSAL: IrregularOrderMotifs}


def payout_rollout(family, law, seed, witness=False):
    rng, task = Random(seed), TASKS[family](seed, law)
    try:
        word = task.reset(law, True, (0., 0.), (False, False))
        previous, memory = KEEP, None
        for age in range(task.horizon - 1):
            if witness:
                decoded = ((word - task.offset) * pow(task.scale, -1, task.modulus) % task.modulus
                           if law == 'observation' else word)
                if hasattr(task, 'remember'):
                    memory = task.remember(decoded, memory, previous, law)
                # Delay the witness to measure the cost of missed opportunities.
                command = KEEP if age < task.horizon // 5 else task.expert(decoded, memory, law)
                if law == 'actions' and command in (SECURE, REVERSE):
                    command = REVERSE if command == SECURE else SECURE
            else:
                command = rng.choice(task.actions)
            word, payout, done = task.step(command, law, True)
            previous = command
            if done:
                value = min(task.ceiling, task.baseline + PressureProcess.width * task.quality(law, True))
                if not isclose(payout, value, abs_tol=1e-12) or not task.baseline <= payout <= task.ceiling:
                    raise ValueError(f'{family} {law} has an invalid neutral payoff')
                return (payout - task.baseline) / (task.ceiling - task.baseline)
        raise ValueError(f'{family} {law} produced no terminal payoff')
    finally:
        task.close()


def payout_check(_design):
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'live-report-group-payout:{family}:{law}'
        values = [payout_rollout(family, law, f'{seed}:{draw}') for draw in range(32)]
        late = payout_rollout(family, law, f'{seed}:delayed-witness', witness=True)
        yield dict(family=family, law=law, draws=len(values), graded=sum(0. < value < 1. for value in values),
                   mean_random_gain=mean(values), min_gain=min(values), max_gain=max(values),
                   delayed_witness_gain=late)

"""New task mechanisms selected after the hosted motion learner seal."""

from math import tanh

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


SIDE = 7
ORIENTATIONS = (1, SIDE, -1, -SIDE)
WALL, OPEN, BRIDGE, RED, BLUE = range(5)
GRID_BASE = 6
GRID_UNIT = GRID_BASE**4
RECENTER = 20*GRID_UNIT


class DisposableCrossings(LateProtectedProcess):
    """Travel on a procedurally blocked track with crossings consumed on exit."""

    horizon, baseline, ceiling = 61, .23, .98
    rates = (.99956, .00018, .00017, .00009)
    actions = KEEP, FAST, SECURE, REVERSE

    def initialize(self):
        self.heading = self.rng.randrange(4)
        self.place = 3*SIDE+3
        reflect = self.rng.choice((-1, 1))
        red, blue = 3*SIDE+3 - 2*SIDE-2*reflect, 3*SIDE+3 + 2*SIDE+2*reflect
        opt = {x+y*SIDE for y in range(1, SIDE-1) for x in range(1, SIDE-1)}
        backbone = {3+3*SIDE, 3+2*SIDE, 3+SIDE, 3+4*SIDE, 3+5*SIDE,
                    red, red+reflect, blue, blue-reflect}
        blocked = self.rng.sample(sorted(opt-backbone), 5)
        bridges = self.rng.sample(sorted(opt-backbone-set(blocked)), 4)
        self.board = {cell: BRIDGE if cell in bridges else OPEN for cell in opt if cell not in blocked}
        self.board.update({red: RED, blue: BLUE})
        self.arrived, self.native_moves = None, 0

    def observe(self, regime, active):
        if self.arrived is not None:
            return 0
        values = tuple(self.board.get(self.place+step, WALL) for step in ORIENTATIONS)
        recoded = regime == 'observation' and active
        if recoded:
            values = values[1:]+values[:1]
        token = (4*self.place+self.heading)*GRID_UNIT + sum(value*GRID_BASE**i for i, value in enumerate(values))+1
        return 3*(token+RECENTER) if recoded else token

    def update(self, command, regime, active):
        if self.arrived is None:
            if command in DRIVE:
                self.heading = (self.heading + (1 if command == REVERSE else -1)) % len(ORIENTATIONS)
            if command == FAST:
                ahead = self.place+ORIENTATIONS[self.heading]
                tile = self.board.get(ahead, WALL)
                if tile != WALL:
                    if self.board[self.place] == BRIDGE and (not active or regime != 'dynamics' or self.heading % 2):
                        del self.board[self.place]
                    self.place = ahead
                    self.native_moves += 1
                    if tile in (RED, BLUE):
                        self.arrived = tile
        self.fault(command)

    def quality(self, regime, active):
        target = BLUE if regime == 'objective' and active else RED
        return float(self.arrived == target)


def track_view(observation, recoded):
    code = observation//3-RECENTER if recoded else observation
    pose, fields = divmod(code-1, GRID_UNIT)
    place, heading = divmod(pose, 4)
    tiles = tuple(fields//GRID_BASE**i % GRID_BASE for i in range(4))
    return place, heading, tiles[-1:]+tiles[:-1] if recoded else tiles


def first_track_move(place, heading, visible, target):
    row, column = divmod(place, SIDE)
    goal_row = 1 if target == RED else SIDE-2
    step = 0
    if row != goal_row and column == SIDE//2:
        step = SIDE if row < goal_row else -SIDE
    elif row == goal_row:
        if column == SIDE//2:
            step = next((direction for direction in (-1, 1) if visible.get(place+direction) == OPEN
                         and visible.get(place+2*direction, target) == target), 0)
        else:
            step = next((direction for direction in (-1, 1) if visible.get(place+direction) == target),
                        1 if column < SIDE//2 else -1)
    if not step:
        return KEEP
    turn = (ORIENTATIONS.index(step)-heading) % 4
    return FAST if not turn else SECURE if turn == 3 else REVERSE


POSITION_RANGE, VELOCITY_RANGE = 121, 81


class BacklashWeld(LateProtectedProcess):
    """Bring a continuous slack transmission into tolerance before an irreversible weld."""

    horizon, baseline, ceiling = 73, .225, .975
    rates = (.99955, .00018, .00017, .00010)
    actions = KEEP, FAST, SECURE, REVERSE
    ready = 52

    def initialize(self):
        self.position = self.rng.uniform(-.55, .55)
        self.velocity = self.rng.uniform(-.12, .12)
        self.tension = self.rng.uniform(-.12, .12)
        self.backlash = self.rng.uniform(.07, .14)
        self.welded = self.fitted = False

    def observe(self, regime, active):
        edited = regime == 'observation' and active
        sense = -1 if edited else 1
        x = min(120, max(0, round(60 + 45*sense*self.position)))
        v = min(80, max(0, round(40 + (18 if edited else 65)*sense*self.velocity)))
        return 1 + x*VELOCITY_RANGE+v + (POSITION_RANGE*VELOCITY_RANGE if self.age >= self.ready else 0)

    def update(self, command, regime, active):
        if self.welded:
            self.fault(command)
            return
        if command == FAST and self.age >= self.ready:
            target = -.66 if regime == 'objective' and active else .66
            self.welded = True
            self.fitted = abs(self.position-target) <= .11 and abs(self.velocity) <= .12
        else:
            sign = -1 if regime == 'dynamics' and active else 1
            force = {SECURE: -sign, REVERSE: sign}.get(command, 0)
            self.tension = .46*self.tension + .54*force
            traction = max(0., abs(self.tension)-self.backlash) * (1 if self.tension >= 0. else -1)
            self.velocity = .72*self.velocity + .18*traction - .014*tanh(3*self.position)
            self.position += self.velocity
        self.fault(command)

    def quality(self, regime, active):
        return float(self.fitted)


def stabilize_for_weld(token, law):
    ready, sensor = divmod(token-1, POSITION_RANGE*VELOCITY_RANGE)
    x, v = divmod(sensor, VELOCITY_RANGE)
    gain = -1 if law == 'observation' else 1
    position, speed = gain*(x-60)/45, gain*(v-40)/(18 if gain == -1 else 65)
    target = -.66 if law == 'objective' else .66
    error = target-position
    if ready and abs(error) <= .07 and abs(speed) <= .07:
        return FAST
    feedback = error - 2.6*speed
    direction = 1 if feedback > .05 else -1 if feedback < -.05 else 0
    if law in ('dynamics', 'aliased', 'misdirected'):
        direction = -direction
    return {1: REVERSE, -1: SECURE, 0: KEEP}[direction]


ROUNDS, PERIOD = 8, 12
QUERY, REPORT, DECIDE, BUSY = 1, 2, 4, 5


class CensoredUrnContracts(LateProtectedProcess):
    """Acquire reports using renewable sampling permits before delayed commitments."""

    horizon, baseline, ceiling = ROUNDS*PERIOD+1, .235, .985
    rates = (.99954, .00019, .00017, .00010)
    actions = KEEP, FAST, SECURE, REVERSE

    def initialize(self):
        first = self.rng.randrange(2)
        self.transitions = [self.rng.random() for _ in range(ROUNDS)]
        self.mode, self.credits = first, 3
        self.reports, self.pending = {}, []
        self.noise = [self.rng.random() for _ in range(self.horizon)]
        self.outcome_noise = [self.rng.random() for _ in range(ROUNDS)]
        self.renew = [self.rng.randrange(2) for _ in range(ROUNDS)]

    def observe(self, regime, active):
        phase = self.age % PERIOD
        if phase in (0, 2, 4):
            return QUERY if self.credits else BUSY
        if self.age in self.reports:
            return REPORT + (self.reports[self.age] ^ int(regime == 'observation' and active))
        return DECIDE if phase == 8 else BUSY

    def update(self, command, regime, active):
        round_index, phase = divmod(self.age, PERIOD)
        if phase in (0, 2, 4) and command == FAST and self.credits:
            self.credits -= 1
            self.reports[self.age + 1] = self.mode ^ int(self.noise[self.age] < .035)
        if phase == 8 and command in DRIVE:
            desired = self.mode ^ int(regime == 'objective' and active)
            won = DRIVE.index(command) == desired and self.outcome_noise[round_index] >= .009
            self.pending.append((self.age + 3, won))
        if phase == PERIOD-1 and round_index+1 < ROUNDS:
            self.credits = min(4, self.credits + 3 + self.renew[round_index])
            self.mode ^= int(self.transitions[round_index] < (.46 if regime == 'dynamics' and active else .28))
        self.fault(command)

    def quality(self, regime, active):
        return sum(success for due, success in self.pending if due < self.age)/ROUNDS

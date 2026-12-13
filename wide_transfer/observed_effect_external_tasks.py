"""Unseen task mechanisms selected after sealing the observed-effect portfolio."""

from math import tanh

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


ACTIVATE = 4
SIDE = 7
OFFSETS = (1, SIDE, -1, -SIDE)
WALL, OPEN, RED, BLUE, RED_STAMP, BLUE_STAMP = range(6)
STENCIL_RADIX = 7
STENCIL_UNIT = STENCIL_RADIX**5
FIRST_CELL = SIDE+1


class IrreversibleStencil(LateProtectedProcess):
    """Apply irreversible stamps to a distributed stencil through local feedback."""

    horizon, baseline, ceiling = 83, .224, .974
    rates = (.99957, .00018, .00016, .00009)
    actions = KEEP, FAST, SECURE, REVERSE, ACTIVATE

    def initialize(self):
        interior = tuple(side*SIDE+column for side in range(1, 6) for column in range(1, 6))
        self.tiles = dict.fromkeys(interior, OPEN)
        marks = self.rng.sample(sorted(set(interior)-{FIRST_CELL}), 4)
        self.tiles.update(zip(marks, (RED, RED, BLUE, BLUE), strict=True))
        self.place, self.heading = FIRST_CELL, self.rng.randrange(4)
        self.remaining = 5
        self.cured = set()
        self.motion = tuple(self.rng.random() for _ in range(self.horizon))

    def observe(self, regime, active):
        edited = regime == 'observation' and active
        nearby = tuple(self.tiles.get(self.place+offset, WALL) for offset in OFFSETS)
        if edited:
            nearby = nearby[2:]+nearby[:2]
        values = (*nearby, self.tiles[self.place])
        packed = (4*self.place+self.heading)*STENCIL_UNIT + sum(value*STENCIL_RADIX**i for i, value in enumerate(values)) + 1
        return 2*packed if edited else packed

    def update(self, command, regime, active):
        if command in DRIVE:
            self.heading = (self.heading+(1 if command == REVERSE else -1))%4
        if command == FAST and self.motion[self.age] >= .012:
            ahead = self.place+OFFSETS[self.heading]
            if ahead in self.tiles:
                self.place = ahead
        if command == ACTIVATE and self.remaining and self.tiles[self.place] in (RED, BLUE):
            if regime == 'dynamics' and active and self.place not in self.cured:
                self.cured.add(self.place)
            else:
                self.tiles[self.place] += RED_STAMP-RED
                self.remaining -= 1
        self.fault(command)

    def quality(self, regime, active):
        name = BLUE_STAMP if regime == 'objective' and active else RED_STAMP
        return float(sum(value == name for value in self.tiles.values()) == 2)


def stencil_view(token, altered):
    raw = token//2 if altered else token
    pose, data = divmod(raw-1, STENCIL_UNIT)
    point, heading = divmod(pose, 4)
    center = data//STENCIL_RADIX**4
    return point, heading, center


def stencil_command(token, law):
    point, heading, center = stencil_view(token, law == 'observation')
    target = BLUE if law == 'objective' else RED
    if center == target:
        return ACTIVATE
    row, column = divmod(point, SIDE)
    if row%2 and column < SIDE-2:
        direction = 0
    elif row%2 == 0 and column > 1:
        direction = 2
    elif row < SIDE-2:
        direction = 1
    else:
        return KEEP
    turn = (direction-heading)%4
    return FAST if not turn else SECURE if turn == 3 else REVERSE


RATE_RANGE, POSITION_RANGE = 97, 121


class ShutteredDriftCapture(LateProtectedProcess):
    """Stabilize a drifting object and commit through a variable-time shutter."""

    horizon, baseline, ceiling = 87, .227, .977
    rates = (.99955, .00018, .00018, .00009)
    actions = KEEP, FAST, SECURE, REVERSE

    def initialize(self):
        self.position = self.rng.uniform(-.36, .36)
        self.rate = self.rng.uniform(-.09, .09)
        self.actuator = 0.
        self.load = self.rng.uniform(-.022, .022)
        self.open_at = self.rng.randrange(48, 61)
        self.gust = tuple(self.rng.uniform(-.009, .009) for _ in range(self.horizon))
        self.accepted = self.rng.random() > .006
        self.captured = self.in_tolerance = False

    def observe(self, regime, active):
        masked = regime == 'observation' and active
        sign = -1 if masked else 1
        position = min(120, max(0, round(60+sign*50*self.position)))
        rate = min(96, max(0, round(48+sign*(27 if masked else 77)*self.rate)))
        return 1 + (position+POSITION_RANGE*int(self.age >= self.open_at))*RATE_RANGE + rate

    def update(self, command, regime, active):
        if not self.captured and command == FAST and self.age >= self.open_at:
            target = -.61 if regime == 'objective' and active else .61
            self.captured = True
            self.in_tolerance = abs(self.position-target) < .13 and abs(self.rate) < .11
        if not self.captured:
            changed = regime == 'dynamics' and active
            command_force = {SECURE: -1., REVERSE: 1.}.get(command, 0.)
            self.actuator = .29*self.actuator + .71*command_force
            transfer = -.186 if changed else .16
            damping = .64 if changed else .73
            self.rate = (damping*self.rate + transfer*self.actuator-.024*tanh(2*self.position)
                         + self.load + self.gust[self.age])
            self.position += self.rate
        self.fault(command)

    def quality(self, regime, active):
        return float(self.captured and self.in_tolerance and self.accepted)


def drift_command(token, law):
    phase, symbol = divmod(token-1, POSITION_RANGE*RATE_RANGE)
    point, speed_bin = divmod(symbol, RATE_RANGE)
    sign = -1 if law == 'observation' else 1
    position = sign*(point-60)/50
    rate = sign*(speed_bin-48)/(27 if sign < 0 else 77)
    target = -.61 if law == 'objective' else .61
    error = target-position
    if phase and abs(error) <= .075 and abs(rate) <= .065:
        return FAST
    drive = error-2.65*rate
    direction = -1 if drive < -.064 else 1 if drive > .064 else 0
    if law in ('dynamics', 'aliased', 'misdirected'):
        direction = -direction
    return {-1: SECURE, 0: KEEP, 1: REVERSE}[direction]


PERIOD, PERIODS = 21, 7
SOURCE_A, SOURCE_B = 11, 12
REPORT_A, REPORT_B = 21, 24
REQUEST_A, REQUEST_B = 41, 42
WAIT = 2
PROBES = (FAST, ACTIVATE)


class LateSpecificationSampling(LateProtectedProcess):
    """Allocate a shared sampling allowance before learning which latent reading will matter."""

    horizon, baseline, ceiling = PERIOD*PERIODS+1, .234, .984
    rates = (.99956, .00018, .00017, .00009)
    actions = KEEP, FAST, SECURE, REVERSE, ACTIVATE

    def initialize(self):
        self.bits = [self.rng.randrange(2), self.rng.randrange(2)]
        self.request = tuple(self.rng.randrange(2) for _ in range(PERIODS))
        self.reports, self.deposits = {}, []
        self.flip = tuple(self.rng.random() for _ in range(2*PERIODS))
        self.noise = tuple(self.rng.random() for _ in range(self.horizon))
        self.settlement = tuple(self.rng.random() for _ in range(PERIODS))
        self.permits = 5

    def observe(self, regime, active):
        epoch, phase = divmod(self.age, PERIOD)
        if self.age in self.reports:
            index, symbol = self.reports[self.age]
            return (REPORT_A, REPORT_B)[index] + (symbol ^ int(regime == 'observation' and active))
        if phase in (0, 3, 6):
            return SOURCE_A if self.permits else WAIT
        if phase in (9, 12, 15):
            return SOURCE_B if self.permits else WAIT
        if phase == 18:
            return (REQUEST_A, REQUEST_B)[self.request[epoch]]
        return WAIT

    def update(self, command, regime, active):
        epoch, phase = divmod(self.age, PERIOD)
        index = 0 if phase in (0, 3, 6) else 1 if phase in (9, 12, 15) else None
        if index is not None and self.permits and command == PROBES[index]:
            self.permits -= 1
            lag = 2 if regime == 'dynamics' and active else 1
            self.reports[self.age+lag] = index, self.bits[index] ^ int(self.noise[self.age] < .018+.013*index)
        if phase == 18 and command in DRIVE:
            wanted = self.bits[self.request[epoch]] ^ int(regime == 'objective' and active)
            self.deposits.append(DRIVE.index(command) == wanted and self.settlement[epoch] >= .009)
        if phase == PERIOD-1 and epoch+1 < PERIODS:
            self.permits = 5
            rate = .42 if regime == 'dynamics' and active else .24
            self.bits = [bit ^ int(self.flip[2*epoch+index] < rate) for index, bit in enumerate(self.bits)]
        self.fault(command)

    def quality(self, regime, active):
        return sum(self.deposits)/PERIODS

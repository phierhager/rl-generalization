"""Unseen relay alignment, coasting capture and source comparison mechanisms."""

from math import tanh

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


ENGAGE = 4
SIDE = 7
OFFSETS = (1, SIDE, -1, -SIDE)
FIRST = SIDE + 1
ALPHABET = 11
CELL_UNIT = ALPHABET**5
EMPTY, WALL, RELAY, LOCKED = 1, 0, 2, 6


class BoundedRelayAlignment(LateProtectedProcess):
    """Align distributed irreversible relays to supply a shared circuit."""

    horizon, baseline, ceiling = 93, .222, .972
    rates = (.99955, .00019, .00017, .00009)
    actions = KEEP, FAST, SECURE, REVERSE, ENGAGE

    def initialize(self):
        interior = tuple(row*SIDE+col for row in range(1, 6) for col in range(1, 6))
        locations = self.rng.sample(tuple(cell for cell in interior if cell != FIRST), 3)
        self.glyphs = {point: self.rng.randrange(4) for point in locations}
        self.interior = frozenset(interior)
        self.place, self.heading = FIRST, self.rng.randrange(4)
        self.locked, self.pending = {}, {}
        self.slip = tuple(self.rng.random() for _ in range(self.horizon))
        self.settled = self.rng.random() > .006

    def code(self, point):
        if point in self.pending or point in self.locked:
            return LOCKED+self.glyphs[point]
        if point in self.glyphs:
            return RELAY+self.glyphs[point]
        return EMPTY if point in self.interior else WALL

    def observe(self, regime, active):
        here = self.code(self.place)
        views = tuple(int(self.place+offset in self.interior) for offset in OFFSETS)
        if regime == 'observation' and active:
            views = views[1:]+views[:1]
            here = ALPHABET-1-here
        packed = (self.place*4+self.heading)*CELL_UNIT
        return packed + sum(value*ALPHABET**i for i, value in enumerate((*views, here))) + 1

    def update(self, command, regime, active):
        for point, (direction, ready) in tuple(self.pending.items()):
            if self.age >= ready:
                self.locked[point] = direction
                del self.pending[point]
        if command in DRIVE:
            self.heading = (self.heading+(1 if command == REVERSE else -1)) % 4
        elif command == FAST and self.slip[self.age] >= .016:
            new = self.place + OFFSETS[self.heading]
            if new in self.interior:
                self.place = new
        elif (command == ENGAGE and self.place in self.glyphs
              and self.place not in self.locked and self.place not in self.pending):
            delay = 5 if regime == 'dynamics' and active else 1
            self.pending[self.place] = (self.heading, self.age+delay)
        self.fault(command)

    def quality(self, regime, active):
        shift = 2*int(regime == 'objective' and active)
        return float(self.settled and all(self.locked.get(point) == (glyph+shift)%4
                                          for point,glyph in self.glyphs.items()))


def relay_command(token, law):
    pose, signal = divmod(token-1, CELL_UNIT)
    point, heading = divmod(pose, 4)
    own = signal//ALPHABET**4
    if law == 'observation':
        own = ALPHABET-1-own
    row, col = divmod(point, SIDE)
    if RELAY <= own < LOCKED:
        destination = (own-RELAY+2*(law == 'objective'))%4
        action = ENGAGE
    elif row%2 and col < 5:
        destination, action = 0, FAST
    elif not row%2 and col > 1:
        destination, action = 2, FAST
    elif row < 5:
        destination, action = 1, FAST
    else:
        return KEEP
    diff = (destination-heading)%4
    return action if diff == 0 else SECURE if diff == 3 else REVERSE


RATE_BINS, POSITION_BINS = 111, 121
COAST = 4


class CoastingCouplerHandoff(LateProtectedProcess):
    """Transfer a moving body through a one-use coupling to an unobserved coast."""

    horizon, baseline, ceiling = 99, .226, .976
    rates = (.99955, .00018, .00017, .00010)
    actions = KEEP, FAST, SECURE, REVERSE

    def initialize(self):
        self.position = self.rng.uniform(-.47, .47)
        self.velocity = self.rng.uniform(-.065, .065)
        self.actuator = 0.
        self.open_at = self.rng.randrange(48, 64)
        self.load = self.rng.uniform(-.009, .009)
        self.drag = self.rng.uniform(.88, .95)
        self.gust = tuple(self.rng.uniform(-.006, .006) for _ in range(self.horizon))
        self.accepted = self.rng.random() > .007
        self.latched = None
        self.flight = 0
        self.release_speed = 0.

    def observe(self, regime, active):
        reverse = regime == 'observation' and active
        sign = -1 if reverse else 1
        x, speed = self.latched if self.latched is not None else (self.position, self.velocity)
        position = min(120, max(0, round(60+sign*41*x)))
        velocity = min(110, max(0, round(55+sign*(82 if reverse else 137)*speed)))
        return 1 + (position+POSITION_BINS*(self.age >= self.open_at))*RATE_BINS + velocity

    def update(self, command, regime, active):
        if self.latched is not None:
            if self.flight < COAST:
                self.velocity = self.drag*self.velocity + self.gust[self.age]
                self.position += self.velocity
                self.flight += 1
        elif command == FAST and self.age >= self.open_at:
            self.latched = self.position, self.velocity
            self.release_speed = self.velocity
        else:
            replacement = regime == 'dynamics' and active
            drive = {SECURE: -1., REVERSE: 1.}.get(command, 0.)
            residue = .42 if replacement else .29
            self.actuator = residue*self.actuator+(1-residue)*drive
            self.velocity = (.68*self.velocity + (-.115 if replacement else .10)*self.actuator
                             - .020*tanh(2*self.position) + self.load + self.gust[self.age])
            self.position += self.velocity
        self.fault(command)

    def quality(self, regime, active):
        direction = -1 if regime == 'objective' and active else 1
        remaining = self.position-.61*direction
        return float(self.accepted and self.flight == COAST and abs(remaining) <= .18
                     and .06 <= self.release_speed*direction <= .24)


def handoff_action(token, law):
    ready, sample = divmod(token-1, RATE_BINS*POSITION_BINS)
    point, rate = divmod(sample, RATE_BINS)
    sign = -1 if law == 'observation' else 1
    x = sign*(point-60)/41
    v = sign*(rate-55)/(82 if sign == -1 else 137)
    direction = -1 if law == 'objective' else 1
    target = .61*direction
    advance = direction*(x+3.25*v-target)
    if ready and abs(advance) <= .15 and .075 <= direction*v <= .225:
        return FAST
    if not ready or advance > .13:
        effort = (target-.58*direction-x) - 2.8*v
    else:
        effort = direction*.12-v
    choice = 1 if effort > .035 else -1 if effort < -.035 else 0
    if law in ('dynamics', 'aliased', 'misdirected'):
        choice = -choice
    return {-1: SECURE, 0: KEEP, 1: REVERSE}[choice]


ROUNDS, PERIOD = 6, 26
SOURCE_A, SOURCE_B = 13, 17
PACKET, HIGH, LOW, EMPTY_PACKET = 23, 41, 46, 9
PROBES = FAST, ENGAGE


class MultiplexedSourceRanking(LateProtectedProcess):
    """Compare two hidden quantities reported over one aliased channel."""

    horizon, baseline, ceiling = ROUNDS*PERIOD+1, .233, .983
    rates = (.99955, .00018, .00016, .00011)
    actions = KEEP, FAST, SECURE, REVERSE, ENGAGE

    def initialize(self):
        self.levels = [self.rng.randrange(3), self.rng.randrange(3)]
        self.request = tuple(self.rng.randrange(2) for _ in range(ROUNDS))
        self.report_lag = tuple(self.rng.randrange(1, 3) for _ in range(self.horizon))
        self.errors = tuple(self.rng.random() for _ in range(self.horizon))
        self.shift = tuple(self.rng.random() for _ in range(2*ROUNDS))
        self.settlement = tuple(self.rng.random() for _ in range(ROUNDS))
        self.pending, self.correct, self.permits = {}, 0, 4

    def observe(self, regime, active):
        turn, tick = divmod(self.age, PERIOD)
        if self.age in self.pending:
            value = self.pending[self.age]
            return PACKET+(2-value if regime == 'observation' and active else value)
        if self.permits and tick in (0,4,8,12,16,20):
            return SOURCE_A if tick < 12 else SOURCE_B
        if tick == 24:
            return (HIGH, LOW)[self.request[turn]]
        return EMPTY_PACKET

    def update(self, command, regime, active):
        turn, tick = divmod(self.age, PERIOD)
        if tick in (0,4,8,12,16,20) and self.permits:
            source = int(tick >= 12)
            if command == PROBES[source]:
                self.permits -= 1
                delay = self.report_lag[self.age]
                if regime == 'dynamics' and active:
                    delay = 3
                noise = int(self.errors[self.age] < .012)
                self.pending[self.age+delay] = (self.levels[source]+noise)%3
        if tick == 24 and command in DRIVE:
            left, right = self.levels
            winner = int(right > left) if self.request[turn] == 0 else int(right < left)
            winner ^= int(regime == 'objective' and active)
            self.correct += DRIVE.index(command) == winner and self.settlement[turn] > .009
        if tick == PERIOD-1 and turn+1 < ROUNDS:
            self.permits = 4
            threshold = .47 if regime == 'dynamics' and active else .27
            self.levels = [(level+int(self.shift[2*turn+i] < threshold))%3 for i,level in enumerate(self.levels)]
        self.fault(command)

    def quality(self, regime, active):
        return self.correct/ROUNDS

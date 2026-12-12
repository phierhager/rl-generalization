"""Native piston contact, chromatographic separation, and intermittent computation."""

from math import sin

from wide_transfer.lease_retention_tasks import DRIVE, PressureProcess, encode
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE


class ScopedProcess(PressureProcess):
    actions = KEEP, SECURE, REVERSE

    def late_echo(self, command, earliest, delayed):
        boundary = earliest if self.law == 'aliased' else delayed
        return command == self.last == REVERSE and self.age >= boundary

    def reset_stratum(self, regime, active, stratum):
        bits = bool(stratum & 1), bool(stratum & 2)
        return self.reset(regime, active, (0., 0.), bits)


class PistonChannel(ScopedProcess):
    """Use native piston motion and collision response to move a rolling load."""

    horizon, baseline, ceiling = 52, .229, .979
    rates = (.99973, .00012, .00010, .00005)
    ramps = {SECURE: (491, 476, 457, 443, 427), REVERSE: (491, 488, 455, 439, 427)}

    def __init__(self, seed, law):
        from pettingzoo.butterfly.pistonball.pistonball import raw_env

        super().__init__(seed, law)
        self.native = raw_env(n_pistons=5, continuous=False, max_cycles=self.horizon,
                              random_drop=True, random_rotate=True, ball_elasticity=.88, time_penalty=0.)

    def initialize(self):
        self.native.reset(seed=self.rng.getrandbits(32))
        self.progress = self.held = 0.
        self.worked = False

    def signals(self, _regime, _active):
        position = self.native.ball.position
        speed = self.native.ball.velocity[0]
        return int(position.y > 430.), int(speed < -18.), min(3, max(0, int((position.x-80.)/33.)))

    def update(self, command, regime, active):
        changing = regime == 'dynamics' and active
        if not self.native.terminate and not self.native.truncate:
            self.native.space.gravity = (0., 880. if changing else 750.)
            ramp = self.ramps.get(command)
            for index, piston in enumerate(self.native.pistonList):
                error = piston.position[1] - ramp[index] if ramp is not None else 0.
                self.native.step(2 if error > 2. else 0 if error < -2. else 1)
            self.worked |= ramp is not None
            if self.worked:
                distance = self.native.distance_to_wall_at_game_start
                travelled = 1. - (self.native.ball_prev_pos-self.native.wall_width)/distance
                self.progress = max(self.progress, travelled)
                self.held = max(0., travelled)
        if changing and command in DRIVE:
            stuck = (not self.native.terminate and self.age >= 8 and self.native.ball.position.y > 444.
                     and abs(self.native.ball.velocity.x) < 18.)
            self.expose(command, stuck and command == self.last, 5, late_fault=self.late_echo(command, 13, 26))

    def quality(self, regime, active):
        achieved = .65*self.progress + .35*self.held if regime == 'objective' and active else self.progress
        return min(1., achieved/.92)

    def close(self):
        self.native.close()


class ChromatographicCut(ScopedProcess):
    """Choose irreversible collection cuts after coupled advection and adsorption."""

    horizon, baseline, ceiling = 57, .238, .988
    rates = (.99954, .00019, .00018, .00009)
    cells, pulse = 7, 10
    target_mass = (1.30, .90)
    masks = (.02, .17, .34)

    def initialize(self):
        self.mobile = [[0.] * self.cells for _ in DRIVE]
        self.bound = [[0.] * self.cells for _ in DRIVE]
        self.phase = self.rng.uniform(0., 6.)
        self.feed = [self.rng.uniform(.90, 1.10) for _ in range(2*self.horizon//self.pulse+2)]
        self.solvent = .44
        self.pool = [[0., 0.], [0., 0.]]

    def flow(self):
        return .53 + .28*self.solvent

    def signals(self, _regime, _active):
        one, two = (state[-1] for state in self.mobile)
        total = one + two
        difference = abs(one-two)
        return int(total >= .105), int(two > one), sum(difference >= threshold for threshold in self.masks)

    def observe(self, regime, active):
        flowing, dominant, precision = self.signals(regime, active)
        if regime == 'observation' and active:
            precision = int(precision > 0)
        return encode(flowing, dominant, precision)

    def update(self, command, regime, active):
        edited = regime == 'dynamics' and active
        flow = self.flow()
        outlet = [flow*mobile[-1] for mobile in self.mobile]
        if command in DRIVE:
            index = DRIVE.index(command)
            for component, amount in enumerate(outlet):
                self.pool[index][component] += amount
            tainted = outlet[1-index] > .115 and outlet[1-index] > 1.5*outlet[index]
            if edited:
                self.expose(command, tainted, 4, late_fault=self.late_echo(command, 15, 30))
        wanted = .72 if command == REVERSE else .44 if command == SECURE else .51
        self.solvent = .77*self.solvent + .23*wanted
        for index, (mobile, bound) in enumerate(zip(self.mobile, self.bound, strict=True)):
            feed = self.feed[2*(self.age//self.pulse)+index] if self.age % self.pulse == index else 0.
            retention = (.13 if index == 0 else .29) + (.035 if edited else 0.) + .02*sin(self.phase+.17*self.age)
            desorb = (.23 if index == 0 else .14) + .14*self.solvent
            incoming = feed
            for place in range(self.cells):
                transported = flow * mobile[place]
                available = mobile[place]-transported+incoming
                exchange = retention*available-desorb*bound[place]
                mobile[place], bound[place] = available-exchange, bound[place]+exchange
                incoming = transported

    def quality(self, regime, active):
        target = int(regime == 'objective' and active)
        desired, contaminant = self.pool[target][target], self.pool[target][1-target]
        return min(1., max(0., desired-.48*contaminant)/self.target_mass[target])


class IntermittentCheckpoint(ScopedProcess):
    """Preserve dependent computation across outages and delayed writes."""

    horizon, baseline, ceiling = 60, .234, .984
    rates = (.99955, .00018, .00017, .00010)
    boot_period = 11

    def initialize(self):
        self.volatility = [self.rng.randrange(2) for _ in range(1+self.horizon//self.boot_period)]
        self.shocks = [self.rng.random() for _ in range(self.horizon)]
        self.loads = [self.rng.randrange(4) for _ in range(self.horizon)]
        self.volatile = self.important = 0
        self.pending = []
        self.durable = self.priority = 0

    def risky(self):
        return self.volatility[self.age//self.boot_period]

    def signals(self, _regime, _active):
        load = self.loads[self.age]
        boot = self.risky() if self.age % self.boot_period == 0 else 2
        return int(self.volatile >= 3), boot, load

    def observe(self, regime, active):
        backlog, boot, load = self.signals(regime, active)
        if regime == 'observation' and active:
            load &= 1
        return encode(backlog, boot, load)

    def update(self, command, regime, active):
        changed = regime == 'dynamics' and active
        crash = self.shocks[self.age] < (.055 + .045*self.risky() + (.035 if changed else 0.))
        if crash:
            self.volatile = self.important = 0
            self.pending = []
        while self.pending and self.pending[0][0] <= self.age:
            _, work, priority = self.pending.pop(0)
            self.durable += work
            self.priority += priority

        load = self.loads[self.age]
        if command == REVERSE:
            work = 1 + int(load in (1, 3))
            self.volatile += work
            self.important += work * int(load % 2 == self.risky())
        elif command == SECURE and self.volatile:
            self.pending.append((self.age+3, self.volatile, self.important))
            self.volatile = self.important = 0
        if changed and command in DRIVE:
            premature = command == self.last == SECURE and load == 3 and self.risky()
            self.expose(command, premature, 4, late_fault=self.late_echo(command, 17, 35))

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., (.24*self.durable+.76*self.priority)/14.)
        return min(1., self.durable/23.)

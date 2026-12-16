"""Native beacon tracking, delayed cable tension, and stochastic laminate curing."""

from math import sin

from wide_transfer.lease_retention_tasks import DRIVE, encode
from wide_transfer.recurrent_screen_tasks import ScopedProcess
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE


class NativeBeaconTracking(ScopedProcess):
    """Use PettingZoo's native arena movement to track a moving inspection beacon."""

    horizon, baseline, ceiling = 78, .229, .979
    rates = (.99971, .00012, .00011, .00006)
    warmup = 6

    def __init__(self, seed, law):
        from pettingzoo.butterfly.knights_archers_zombies.knights_archers_zombies import raw_env
        from pettingzoo.butterfly.knights_archers_zombies.src.interval import Interval

        super().__init__(seed, law)
        self.native = raw_env(spawn_delay=37, num_archers=0, num_knights=1, max_zombies=1, max_arrows=0,
                              killable_knights=False, max_cycles=self.horizon)
        self.interval = Interval

    def initialize(self):
        self.native.reset(seed=self.rng.getrandbits(32))
        self.native.zombie_spawn_interval = self.interval(37)
        self.player = self.native.agent_map[self.native.possible_agents[0]]
        self.target = self.rng.randrange(280, 420)
        self.velocity = self.rng.choice((-25, 25))
        self.player.rect.centery = self.target
        self.engaged = False
        self.progress = self.precise = 0.
        self.moved = self.current_streak = self.native_frames = 0

    def observe(self, regime, active):
        if self.age < self.warmup:
            return 0
        gap = self.target-self.player.rect.centery
        need = 1 if gap < -12 else 2 if gap > 12 else 0
        detail = 0 if regime == 'observation' and active else min(3, abs(gap)//24)
        return 1 + need + 3*detail

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        before = self.player.rect.centery
        if not self.native.game_over and self.native.frames < self.native.max_cycles:
            self.player.speed = 22 if altered else 25
            self.native.step(0 if command == SECURE else 1 if command == REVERSE else 5)
        moved = before != self.player.rect.centery
        self.engaged |= moved
        self.moved += moved
        self.current_streak = self.current_streak+1 if moved else 0
        self.native_frames = max(self.native_frames, self.current_streak)
        if self.age >= self.warmup:
            if self.engaged and not self.native.game_over:
                gap = max(0, abs(self.player.rect.centery-self.target)-27)
                self.progress += max(0., 1.-gap/60)
                self.precise += max(0., 1.-gap/48)
            proposed = self.target+self.velocity
            if proposed < 155 or proposed > 565:
                self.velocity = -self.velocity
            self.target += self.velocity
        if altered and command in DRIVE:
            self.expose(command, False, 4, late_fault=self.late_echo(command, 18, 34))

    def quality(self, regime, active):
        amount = self.precise if regime == 'objective' and active else self.progress
        return min(1., amount/(self.horizon-1-self.warmup))

    def close(self):
        self.native.close()


class CableTension(ScopedProcess):
    """Set a moving web's tension through delayed drive and irreversible yielding."""

    horizon, baseline, ceiling = 72, .227, .977
    rates = (.99960, .00015, .00017, .00008)
    warmup = 7

    def initialize(self):
        self.drift = self.rng.uniform(0., 6.)
        self.extension = self.rng.uniform(.46, .54)
        self.viscous = .04
        self.plastic = 0.
        self.command_delay = [0, 0, 0]
        self.settlements = []
        self.output = self.precise = 0.
        self.engaged = False

    def observe(self, regime, active):
        if self.age < self.warmup:
            return 0
        band = min(15, int(self.extension*16))
        stress = int(self.plastic > .10)
        return 1 + band + 16*int(stress and not (regime == 'observation' and active))

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        steering = (command == SECURE)-(command == REVERSE)
        delayed = self.command_delay.pop(0)
        self.command_delay.append(steering)
        self.engaged |= steering != 0
        rate = .018*delayed + .002*sin(self.drift+.32*self.age)
        self.extension = min(.97, max(.03, self.extension + rate - .001*self.plastic))
        self.viscous = .83*self.viscous+.17*self.extension*self.extension
        load = .56*self.extension*self.extension*self.extension + self.viscous
        yield_point = .27 if altered else .74
        self.plastic = min(.96, self.plastic + .07*max(0., load-yield_point))
        if self.engaged and 21 <= self.age < self.horizon-6:
            target = .34375 if altered else .71875
            gap = max(0., abs(self.extension-target)-.07)
            accepted = (1.-self.plastic)*max(0., 1.-(gap/.12)**2)
            self.settlements.append((self.age+4, accepted, accepted*(1.-min(.15, 1.5*abs(rate)))))
        for due, carried, steady in self.settlements:
            if due <= self.age:
                self.output += carried
                self.precise += steady
        self.settlements = [(due, carried, steady) for due, carried, steady in self.settlements if due > self.age]
        if altered and command in DRIVE:
            self.expose(command, False, 5, late_fault=self.late_echo(command, 19, 34))

    def quality(self, regime, active):
        stable = regime == 'objective' and active
        progress = self.precise if stable else self.output
        return min(1., progress/(.96*(self.horizon-27)))


class LatentLaminate(ScopedProcess):
    """Combine an early hidden material cue with stochastic late layer readings."""

    horizon, baseline, ceiling = 69, .237, .987
    rates = (.99965, .00014, .00014, .00007)
    first_layer, last_layer = 14, 55

    def initialize(self):
        self.polarity = self.rng.randrange(2)
        self.layers = [(self.rng.randrange(3), self.rng.uniform(.84, 1.)) for _ in range(self.horizon)]
        self.layers[self.first_layer] = (1, .94)
        self.capacity = sum(mass for kind, mass in self.layers[self.first_layer:self.last_layer] if kind)
        self.pending = []
        self.accepted, self.defects = [0., 0.], [0., 0.]

    def signals(self, regime, active):
        kind = self.layers[self.age][0] if self.first_layer <= self.age < self.last_layer else 0
        pending = min(3, len(self.pending))
        if regime == 'observation' and active:
            pending = int(pending > 0)
        return kind, self.polarity if self.age < 2 else 2, pending

    def observe(self, regime, active):
        return encode(*self.signals(regime, active))

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        if self.first_layer <= self.age < self.last_layer and command in DRIVE:
            kind, mass = self.layers[self.age]
            if kind:
                grade = int(command == REVERSE) ^ self.polarity ^ int(kind == 2)
                self.pending.append((self.age+(9 if altered else 5), grade, mass))
                self.defects[1-grade] += .5*mass
            else:
                for grade in (0, 1):
                    self.defects[grade] += .12
        for due, grade, mass in self.pending:
            if due <= self.age:
                self.accepted[grade] += mass
        self.pending = [(due, grade, mass) for due, grade, mass in self.pending if due > self.age]
        if altered and command in DRIVE:
            self.expose(command, False, 5, late_fault=self.late_echo(command, 19, 34))

    def quality(self, regime, active):
        grade = int(regime == 'objective' and active)
        return min(1., max(0., self.accepted[grade]-self.defects[grade])/self.capacity)

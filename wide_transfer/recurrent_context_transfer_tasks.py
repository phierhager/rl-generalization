"""Native paddle coordination, optical resonance control and latent archive restoration."""

from math import sin

from wide_transfer.lease_retention_tasks import DRIVE, encode
from wide_transfer.recurrent_screen_tasks import ScopedProcess
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE


class NativeCooperativePong(ScopedProcess):
    """Coordinate native paddles using delayed public ball alignment readings."""

    horizon, baseline, ceiling = 78, .232, .982
    rates = (.99971, .00012, .00011, .00006)
    warmup = 6

    def __init__(self, seed, law):
        from numpy.random import default_rng
        from pettingzoo.butterfly.cooperative_pong.cooperative_pong import CooperativePong

        super().__init__(seed, law)
        self.native = CooperativePong(default_rng(self.rng.getrandbits(32)), ball_speed=9., left_paddle_speed=8.,
                                     right_paddle_speed=8., cake_paddle=False, max_cycles=self.horizon)
        # The task publishes native state measurements. The renderer supplies no transition state.
        self.native.render = lambda: None

    def initialize(self):
        self.native.reset()
        self.bounces = self.moved = self.native_frames = 0
        self.engaged = False

    def alignment(self):
        ball = self.native.ball
        target = self.native.p0 if ball._speed[0] < 0. else self.native.p1
        return ball._rect.centery - target.rects[0].centery

    def observe(self, regime, active):
        if self.age < self.warmup or self.native.terminate:
            return 0
        gap = self.alignment()
        edge = 1 if gap < -4 else 2 if gap > 4 else 0
        resolution = 1 if regime == 'observation' and active else 3
        return 1 + edge + 3*min(resolution, abs(gap)//13)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        court = self.native
        if not court.terminate and not court.truncate:
            ball = court.ball
            from_left = bool(ball._speed[0] < 0.)
            paddle = court.p0 if from_left else court.p1
            before = paddle.rects[0].centery
            action = 1 if command == SECURE else 2 if command == REVERSE else 0
            ball._bounce_randomness = altered
            saved = court.num_frames
            court.step(action if from_left else 0, court.agents[0])
            court.step(0 if from_left else action, court.agents[1])
            self.native_frames += court.num_frames-saved
            self.moved += paddle.rects[0].centery != before
            self.engaged |= action != 0
            self.bounces += from_left != bool(ball._speed[0] < 0.)
        if altered and command in DRIVE:
            self.expose(command, False, 4, late_fault=self.late_echo(command, 16, 31))

    def quality(self, regime, active):
        if not self.engaged or not self.bounces:
            return 0.
        survival = max(0., (self.native_frames-19)/(self.horizon-20))
        if regime == 'objective' and active:
            return min(1., .9*survival + .1*min(1., self.bounces/2))
        return min(1., survival)

    def close(self):
        self.native.close()


class OpticalCavity(ScopedProcess):
    """Track optical resonance through thermal drift and cumulative irreversible degradation."""

    horizon, baseline, ceiling = 64, .226, .976
    rates = (.99962, .00013, .00017, .00008)
    warmup = 8

    def initialize(self):
        self.phase = self.rng.uniform(.465, .535)
        self.drift = self.rng.uniform(0., 6.)
        self.velocity, self.heat, self.quality_factor = 0., .15, 1.
        self.emitted = self.stable = 0.
        self.engaged = False

    def signals(self, regime, active):
        if self.age < self.warmup:
            return 0, 0, 0
        return 1, int(self.heat > .40), min(15, int(self.phase*16))

    def observe(self, regime, active):
        ready, hot, band = self.signals(regime, active)
        return 0 if not ready else 1 + band + 16*int(hot and not (regime == 'observation' and active))

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        steer = (command == SECURE)-(command == REVERSE)
        self.engaged |= steer != 0
        self.velocity = .53*self.velocity + .020*steer
        oscillation = .003*sin(self.drift+.24*self.age)
        self.phase = min(.96, max(.04, self.phase+self.velocity+oscillation))
        load = (.12 if altered else .017)*max(0., (self.phase-.49)/.24)
        self.heat = .88*self.heat + .020 + .015*abs(steer) + load
        self.quality_factor *= 1.-min(.075, .08*max(0., self.heat-.46))
        if self.engaged and self.age >= 15:
            center = .34375 if altered else .71875
            resonance = max(0., 1.-((self.phase-center)/.165)**2)
            light = self.quality_factor*resonance
            self.emitted += light
            self.stable += light*(1.-min(.20, 2.*abs(self.velocity)))
        if altered and command in DRIVE:
            self.expose(command, False, 5, late_fault=self.late_echo(command, 18, 33))

    def quality(self, regime, active):
        value, multiplier = (self.stable, .94) if regime == 'objective' and active else (self.emitted, .96)
        return min(1., value/(multiplier*(self.horizon-16)))


class ArchiveRestoration(ScopedProcess):
    """Restore a latent page ordering without erasing its delayed integrity marks."""

    horizon, baseline, ceiling = 67, .238, .988
    rates = (.99964, .00014, .00015, .00007)
    first_page, last_page = 14, 54

    def initialize(self):
        self.orientation = self.rng.randrange(2)
        self.ink = [self.rng.uniform(.93, 1.) for _ in range(self.horizon)]
        self.pending = []
        self.restored, self.erased = [0., 0.], [0., 0.]

    def signals(self, regime, active):
        tag = self.orientation if self.age < 2 else 2
        meter = min(3, len(self.pending))
        if regime == 'observation' and active:
            meter = int(meter > 0)
        return int(self.first_page <= self.age < self.last_page), tag, meter

    def observe(self, regime, active):
        return encode(*self.signals(regime, active))

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        if self.first_page <= self.age < self.last_page and command in DRIVE:
            surface = int(command == REVERSE) ^ self.orientation ^ (self.age % 2)
            due = self.age + (8 if altered else 5)
            self.pending.append((due, surface, self.ink[self.age]))
            self.erased[1-surface] += .60
        for due, surface, value in self.pending:
            if due <= self.age:
                self.restored[surface] += value
        self.pending = [(due, surface, value) for due, surface, value in self.pending if due > self.age]
        if altered and command in DRIVE:
            self.expose(command, False, 5, late_fault=self.late_echo(command, 18, 33))

    def quality(self, regime, active):
        target = int(regime == 'objective' and active)
        net = self.restored[target]-self.erased[target]
        return min(1., max(0., net)/(.95*(self.last_page-self.first_page)))

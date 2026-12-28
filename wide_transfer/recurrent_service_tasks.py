"""Native particle coordination, thermal storage, and latent acoustic decisions."""

from math import sin

import numpy as np

from wide_transfer.lease_retention_tasks import DRIVE, PressureProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


class ParticleCoverage(PressureProcess):
    """Cover moving landmarks using native MPE2 inertia and contact response."""

    horizon, baseline, ceiling = 56, .226, .976
    ordinary, aligned = (.00062, .00035), (.51, .64)

    def __init__(self, seed, law):
        from mpe2.simple_spread.simple_spread import Scenario

        super().__init__(seed, law)
        self.scenario = Scenario()
        self.world = self.scenario.make_world(2)

    def initialize(self):
        self.scenario.reset_world(self.world, np.random.default_rng(self.rng.randrange(2**32)))
        left, right = self.world.agents
        left.state.p_pos[:] = self.rng.uniform(-.30, -.13), -.12
        right.state.p_pos[:] = self.rng.uniform(.24, .34), .12
        self.phase = self.rng.uniform(-2., 2.)
        self.credit = self.centered = 0.
        self.departed = self.left_course = False
        self.beacons(0)

    def beacons(self, age):
        left, right = self.world.landmarks
        left.state.p_pos[:] = -.28+.12*sin(self.phase+.15*age), -.12
        right.state.p_pos[:] = .28+.10*sin(self.phase+.12*age), .12

    def error(self):
        agent = self.world.agents[0]
        wanted = self.world.landmarks[0].state.p_pos[0]
        return float(wanted-agent.state.p_pos[0]-.24*agent.state.p_vel[0])

    def signals(self, _regime, _active):
        error = self.error()
        velocity = self.world.agents[0].state.p_vel[0]
        return int(error >= 0.), int(velocity > 0.), min(3, int(abs(error)/.023))

    def update(self, command, regime, active):
        if self.left_course:
            return
        moving = regime == 'dynamics' and active
        self.world.damping = .17 if moving else .25
        left, right = self.world.agents
        self.departed |= command != KEEP
        lateral = .76*(command == SECURE)-.76*(command == REVERSE)+1.65*(command == FAST)
        wind = .055*sin(self.phase+.29*self.age) if moving else 0.
        correction = np.clip(5.*(self.world.landmarks[1].state.p_pos-right.state.p_pos)-1.5*right.state.p_vel, -.9, .9)
        left.action.u = np.array([lateral+wind, 3.*(-.12-left.state.p_pos[1])])
        right.action.u = correction
        self.world.step()
        collision = bool(self.scenario.is_collision(left, right))
        self.left_course = bool(abs(left.state.p_pos[0]) > .87)
        if self.departed:
            covered = max(0., 1.+1.7*float(self.scenario.global_reward(self.world)))
            self.credit += covered
            self.centered += covered * (.6+.4*(abs(self.error()) < .073))
        if moving and command in DRIVE:
            hidden = (command == self.last == REVERSE and self.age >= 16
                      and (self.law == 'aliased' or self.age >= 29))
            self.expose(command, collision and self.age >= 14 or self.left_course, 3, late_fault=hidden)
        if moving and command == FAST and (collision or self.left_course):
            self.defer_loss(3)
        self.beacons(self.age+1)

    def quality(self, regime, active):
        score = self.centered if regime == 'objective' and active else self.credit
        return min(1., score/48.)


class PhaseBuffer(PressureProcess):
    """Meter heat recovery from a porous store with phase hysteresis."""

    horizon, baseline, ceiling = 58, .231, .981
    ordinary, aligned = (.0014, .00050), (.56, .62)

    def initialize(self):
        self.energy = self.rng.uniform(.28, .39)
        self.jacket = self.rng.uniform(.34, .43)
        self.phase = self.rng.uniform(-2., 2.)
        self.melt, self.wear = 0., 1.
        self.pipe = [0., 0., 0., 0., 0.]
        self.yielded = self.clean = 0.
        self.streak = 0

    def signals(self, _regime, _active):
        return int(self.energy >= .57), int(self.jacket >= .69), min(3, int(5*self.energy))

    def update(self, command, regime, active):
        moving = regime == 'dynamics' and active
        ambient = .33 + .06*sin(self.phase+.20*self.age)
        heat = .161*(command == SECURE) + .26*(command == FAST)
        draw = min(self.energy-.22, .14*self.wear) if command == REVERSE else 0.
        draw = max(0., draw)
        warming = max(0., min(1., (self.energy-.54)/.16))
        cooling = max(0., min(1., (self.energy-.42)/.17))
        aim = warming if heat > 0 else cooling
        self.melt = .78*self.melt + .22*aim
        leakage = (.025 if moving else .013) * (1.+self.melt) * max(0., self.energy-ambient)
        transfer = heat * (.94-.13*self.melt)
        self.energy = min(1., max(0., self.energy+transfer-draw-leakage))
        self.jacket = min(1., .68*self.jacket + .32*ambient + 1.3*heat - .17*draw)
        self.wear *= 1. - .032*max(0., self.jacket-.71)
        released = self.pipe.pop(0)
        self.yielded += released
        self.clean += released * (1.-.4*max(0., self.jacket-.52))
        self.pipe.append(draw*(.76+.24*self.melt))
        self.streak = self.streak+1 if command == self.last else 1
        if moving and command in DRIVE:
            hidden = (command == self.last == REVERSE and self.age >= 15
                      and (self.law == 'aliased' or self.age >= 29))
            stress = self.age >= 13 and self.streak >= 4 and (self.energy < .24 or self.jacket > .83)
            self.expose(command, stress, 4, late_fault=hidden)
        if moving and command == FAST and self.jacket > .69:
            self.defer_loss(3)

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., self.clean/3.05)
        return min(1., self.yielded/3.12)


class AcousticArray(PressureProcess):
    """Steer a directional receiver while sparse, delayed labels settle earlier decisions."""

    horizon, baseline, ceiling = 52, .237, .987
    ordinary, aligned = (.0018, .00062), (.54, .64)

    def initialize(self):
        self.source = self.rng.randrange(2)
        self.flips = [self.rng.random() for _ in range(self.horizon+1)]
        self.echoes = [self.rng.random() for _ in range(self.horizon+1)]
        self.lags = [self.rng.randrange(3) for _ in range(self.horizon+1)]
        self.orientation = .5
        self.settlements = []
        self.labels = [0, 0]
        self.precise = 0.
        self.streak = 0

    def signals(self, _regime, _active):
        aged = self.echoes[self.age]
        aligned = abs(self.orientation-self.source) < .45
        directional = self.source if aged < (.975 if aligned else .950) else 2
        balance = self.source if aged < .981 else 1-self.source
        confidence = min(3, int(4*abs(self.orientation-self.source)))
        return balance, directional, confidence

    def update(self, command, regime, active):
        for due, shade, correct, quality in self.settlements:
            if due == self.age:
                self.labels[shade] += correct
                self.precise += quality
        self.settlements = [item for item in self.settlements if item[0] > self.age]
        moving = regime == 'dynamics' and active
        if command != KEEP:
            shade = self.source if command == FAST else DRIVE.index(command)
            correct = int(shade == self.source)
            self.orientation = .60*self.orientation + .40*shade
            quality = correct * (.77+.23*(1.-abs(self.orientation-self.source)))
            self.settlements.append((self.age+3+self.lags[self.age], shade, correct, quality))
            self.streak = 0 if correct else self.streak+1
            if moving and command in DRIVE:
                hidden = (command == self.last == REVERSE and self.age >= 15
                          and (self.law == 'aliased' or self.lags[self.age] == 2))
                self.expose(command, self.streak >= 5, 4, late_fault=hidden)
            if moving and command == FAST and self.age >= 12:
                self.defer_loss(3)
        else:
            self.streak = 0
        if self.flips[self.age] < (.24 if moving else .15):
            self.source = 1-self.source

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., self.precise/43.)
        return min(1., sum(self.labels)/43.)

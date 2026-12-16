"""Native pursuit, compressor surge control, and latent skill retention."""

from math import sin, sqrt

from wide_transfer.lease_retention_tasks import DRIVE, encode
from wide_transfer.recurrent_screen_tasks import ScopedProcess
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE


class NativePursuit(ScopedProcess):
    """Coordinate a pursuit agent through native stochastic capture dynamics."""

    horizon, baseline, ceiling = 54, .232, .982
    rates = (.99967, .00014, .00013, .00006)
    evaders = 9

    def __init__(self, seed, law):
        from numpy import zeros
        from pettingzoo.sisl.pursuit.pursuit_base import Pursuit

        super().__init__(seed, law)
        self.native = Pursuit(x_size=11, y_size=9, n_pursuers=2, n_evaders=self.evaders, max_cycles=self.horizon,
                              obs_range=7, n_catch=1, catch_reward=1., urgency_reward=0., tag_reward=0.,
                              surround=False, center_box_size=(0, 0))
        # Tag credit is always zero. Pursuit still settles captures in its native step.
        no_tag_credit = zeros(self.native.num_agents)
        self.native.reward = lambda: no_tag_credit

    def initialize(self):
        self.native._seed(self.rng.getrandbits(32))
        self.native.reset()
        self.captured = self.moved = 0
        self.quick = 0.
        self.joined = False
        self.aim = self.displacement()

    def displacement(self):
        model = self.native
        position = model.pursuer_layer.get_position(0)
        best = None
        for index in range(model.evader_layer.n_agents()):
            x, y = model.evader_layer.get_position(index)
            dx, dy = int(x-position[0]), int(y-position[1])
            candidate = abs(dx)+abs(dy), dx, dy
            if best is None or candidate < best:
                best = candidate
        return (0, 0) if best is None else best[1:]

    def signals(self, _regime, _active):
        dx, dy = self.aim
        return int(self.native.evader_layer.n_agents() > 0), int(abs(dy) > abs(dx)), int(dx != 0)+2*int(dy != 0)

    def update(self, command, regime, active):
        dynamic = regime == 'dynamics' and active
        model = self.native
        if model.evader_layer.n_agents():
            dx, dy = self.aim
            axis = (1 if dx > 0 else 0 if dx < 0 else 4) if command == SECURE else (
                2 if dy > 0 else 3 if dy < 0 else 4) if command == REVERSE else 4
            before = model.evader_layer.n_agents()
            position = tuple(model.pursuer_layer.get_position(0))
            self.joined |= command in DRIVE
            # The stationary partner needs no move phase. Close the native round on this move.
            model.step(axis, 0, True)
            self.moved += tuple(model.pursuer_layer.get_position(0)) != position
            if dynamic and self.age % 4 == 0:
                for index in range(model.evader_layer.n_agents()):
                    motion = model.evader_controller.act(model.model_state)
                    model.evader_layer.move_agent(index, motion)
                model.model_state[2] = model.evader_layer.get_state_matrix()
            self.aim = self.displacement()
            if self.joined:
                caught = before-model.evader_layer.n_agents()
                self.captured += caught
                self.quick += caught * (1.-.35*self.age/self.horizon)
        if dynamic and command in DRIVE:
            self.expose(command, False, 4, late_fault=self.late_echo(command, 16, 30))

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., self.quick/5.65)
        return min(1., self.captured/8.)

    def close(self):
        self.native.close()


class CompressorSurge(ScopedProcess):
    """Maintain flow against nonlinear back pressure and lasting surge wear."""

    horizon, baseline, ceiling = 59, .226, .976
    rates = (.99952, .00019, .00020, .00009)
    target = 24.

    def initialize(self):
        self.flow = self.rng.uniform(.39, .48)
        self.pressure = self.rng.uniform(.40, .49)
        self.rotor = self.rng.uniform(.56, .62)
        self.phase = self.rng.uniform(0., 6.)
        self.wear = 1.
        self.processed = self.stable = 0.
        self.engaged = False

    def signals(self, _regime, _active):
        return int(self.flow < .52), int(self.rotor >= .75), sum(self.pressure >= level for level in (.54, .64, .77))

    def update(self, command, regime, active):
        dynamic = regime == 'dynamics' and active
        target_speed = .95 if command == SECURE else .57 if command == REVERSE else .38
        self.rotor = .78*self.rotor+.22*target_speed
        release = (.44 if dynamic else .66) + .31*(command == REVERSE)
        head = .37+1.04*self.rotor-.48*self.flow*self.flow + .035*sin(self.phase+.19*self.age)
        self.flow = min(1.12, max(.08, self.flow+.19*(head-self.pressure-.28*self.flow)))
        self.pressure = min(1.22, max(.14, self.pressure+.23*(self.flow-release*sqrt(self.pressure))))
        threshold = .60 if dynamic else .86
        surge = max(0., self.pressure-threshold)
        self.wear *= 1. - min(.09, .17*surge)
        self.engaged |= command in DRIVE
        if self.engaged:
            efficiency = max(.07, 1.-3.5*surge)
            net = self.flow*self.wear*efficiency
            self.processed += net
            self.stable += net*max(.24, 1. - .8*abs(self.pressure-.56))
        if dynamic and command in DRIVE:
            stressed = command == self.last == SECURE and self.pressure > .72 and self.age >= 10
            self.expose(command, stressed, 4, late_fault=self.late_echo(command, 15, 32))

    def quality(self, regime, active):
        if regime == 'objective' and active:
            return min(1., self.stable/(.91*self.target))
        return min(1., self.processed/self.target)


class SkillRetention(ScopedProcess):
    """Allocate practice under persistent latent skill and deferred service outcomes."""

    horizon, baseline, ceiling = 62, .236, .986
    rates = (.99959, .00017, .00016, .00008)

    def initialize(self):
        self.skill_type = self.rng.randrange(2)
        self.noise = [self.rng.random() for _ in range(self.horizon)]
        self.ability = [self.rng.uniform(.42, .49) for _ in DRIVE]
        self.fatigue = [0., 0.]
        self.deliveries = []
        self.total = [0., 0.]

    def signals(self, _regime, _active):
        initial_hint = self.skill_type if self.age < 2 else 2
        queue = min(3, len(self.deliveries))
        return int(self.age % 3 == 0), initial_hint, queue

    def observe(self, regime, active):
        training, memory, queue = self.signals(regime, active)
        if regime == 'observation' and active:
            queue = int(queue > 0)
        return encode(training, memory, queue)

    def update(self, command, regime, active):
        dynamic = regime == 'dynamics' and active
        waiting = []
        for due, crew, value in self.deliveries:
            if due <= self.age:
                self.total[crew] += value
            else:
                waiting.append((due, crew, value))
        self.deliveries = waiting
        selected = DRIVE.index(command) if command in DRIVE else None
        for crew in range(2):
            if selected == crew:
                self.ability[crew] += (.13 if dynamic else .15)*(1.-self.ability[crew])
                self.fatigue[crew] = min(1., self.fatigue[crew]+.40)
                earned = self.ability[crew]*(1.-.30*self.fatigue[crew])*(.90+.20*self.noise[self.age])
                self.deliveries.append((self.age+5+int(dynamic), crew, earned))
            else:
                self.ability[crew] *= .985
                self.fatigue[crew] *= .48
        if dynamic and command in DRIVE:
            overloaded = command == self.last == SECURE and self.fatigue[0] > .81 and self.age >= 11
            self.expose(command, overloaded, 4, late_fault=self.late_echo(command, 17, 34))

    def quality(self, regime, active):
        priority = self.skill_type ^ int(regime == 'objective' and active)
        gain = self.total[priority]-.60*self.total[1-priority]
        return min(1., max(0., gain)/19.)

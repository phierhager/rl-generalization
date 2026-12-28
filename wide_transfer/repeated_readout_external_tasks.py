"""Native pursuit, active suspension, and measurements with source-dependent errors."""

from functools import cache
from math import cos, pi, sin, tanh
from pathlib import Path

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP


@cache
def waterworld_sources():
    from pettingzoo.sisl.waterworld import waterworld_base, waterworld_models

    return tuple(Path(module.__file__) for module in (waterworld_base, waterworld_models))


@cache
def capture(side, command, offset, edited):
    """Run the stock Waterworld contacts on a short lane with one moving target."""
    from pettingzoo.sisl.waterworld.waterworld_base import WaterworldBase

    world = WaterworldBase(n_pursuers=1, n_evaders=1, n_poisons=1, n_obstacles=1,
                           obstacle_coord=[(.12, .85)], n_coop=1, n_sensors=8, radius=.019,
                           pursuer_max_accel=.10, pursuer_speed=.27 if edited else .35, evader_speed=.04,
                           encounter_reward=0., thrust_penalty=0., food_reward=1., FPS=30)
    world._seed(143)
    world.reset()
    scale = world.pixel_scale
    sign = 2*side-1
    agent, target, avoided = world.pursuers[0], world.evaders[0], world.poisons[0]
    agent.reset_position(.5*scale, .5*scale)
    target.reset_position((.5+sign*.16)*scale, (.5+.007*offset)*scale)
    avoided.reset_position(.85*scale, .85*scale)
    agent.reset_velocity(0., 0.)
    target.reset_velocity(.02*sign*scale, 0.)
    avoided.reset_velocity(0., 0.)
    moved = 0
    for _ in range(26):
        prior = agent.body.position.x
        world.step(((2*command-1)*.9, 0.), 0, True)
        moved += abs(agent.body.position.x-prior) > .001
        if world.last_rewards[0] > 0.:
            return 1., moved
    return 0., moved


@cache
def suspension_work(orientation, shape, load, command, edited):
    """Integrate both masses of an actively isolated suspension over a road pulse."""
    chassis = velocity = wheel = radial_speed = work = 0.
    dt = .006
    phase = 1.-2.*(orientation ^ edited)
    stiffness, damp = 17.+2.*shape, 3.5+.8*int(edited)
    period = .36+.07*shape
    for step in range(146):
        time = dt*step
        road = phase*(.082+.012*load)*(1.-cos(2.*pi*time/period)) if time < period else 0.
        force = stiffness*(wheel-chassis)+damp*(radial_speed-velocity)+1.8*tanh(5.*(wheel-chassis))
        planted = (2.*command-1)*.46*sin(2.*pi*time/(.38+.07*shape))
        acceleration = (force+planted)/(1.+.13*load)
        radial_speed += dt*(61.*(road-wheel)-force-planted)/.42
        velocity += dt*acceleration
        wheel += dt*radial_speed
        chassis += dt*velocity
        work += dt*acceleration**2
    return work


def suspension_command(orientation, shape, edited, alternate):
    select = max if alternate else min
    return select(range(2), key=lambda command: suspension_work(orientation, shape, 0, command, edited))


class MeasurementLots(LateProtectedProcess):
    """Keep short-lived report streams separate across irreversible commitments."""

    actions = KEEP, FAST, *DRIVE
    anchor, probe, choose = 1, 2, 11
    CALIBRATION, REPORT = 30, 50
    rates = (.99948, .00022, .00020, .00010)

    def initialize(self):
        self.total = [0., 0.]
        self.native_moves = 0
        self.refresh()

    def refresh(self):
        self.signal = self.rng.getrandbits(1)
        self.calibration = self.rng.getrandbits(1)
        self.calibrated, self.pending = False, None
        self.received = {}
        self.slots = self.sample_times()
        self.delays = tuple(self.rng.randrange(1, 3) for _ in self.slots)
        self.noise = tuple(self.rng.random() for _ in self.slots)
        self.credit = self.rng.uniform(.984, 1.)
        self.lot_setup()

    def lot_setup(self):
        pass

    def sample_times(self):
        return self.queries

    def observe(self, law, active):
        age = self.age % self.width_steps
        masked = law == 'observation' and active
        if age == 0:
            return self.anchor
        if age in self.slots:
            return self.probe
        if age == self.commit:
            return self.choose
        if age == 2 and self.calibrated:
            return self.CALIBRATION+(3-self.calibration if masked else self.calibration)
        if age in self.received:
            packet = self.received[age]
            return self.REPORT+(7-packet if masked else packet)
        return 0

    def sample(self, index, edited):
        return self.signal ^ self.calibration ^ int(self.noise[index] >= self.accuracy)

    def update(self, command, law, active):
        age = self.age % self.width_steps
        edited = law == 'dynamics' and active
        if command == FAST and age == 0:
            self.calibrated = True
        if command == FAST and age in self.slots:
            index = self.slots.index(age)
            self.received[age+self.delays[index]] = self.sample(index, edited)
        if age == self.commit and command in DRIVE:
            self.pending = DRIVE.index(command)
        if age == self.width_steps-1:
            if self.pending is not None:
                self.settle(edited)
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots


class NativeSonarPursuit(MeasurementLots):
    """Choose a native pursuit direction from a variable number of noisy pings."""

    lots, width_steps, commit = 4, 24, 21
    horizon, baseline, ceiling = lots*width_steps+1, .222, .972
    queries = 5, 8, 11, 14, 17
    accuracy = .868
    rates = (.99952, .00020, .00019, .00009)

    def sample_times(self):
        return self.queries[:3] if self.rng.getrandbits(1) else self.queries

    def lot_setup(self):
        self.offset = self.rng.randrange(-2, 3)

    def settle(self, edited):
        for goal in (0, 1):
            earned, moved = capture(self.signal ^ goal, self.pending, self.offset, edited)
            self.total[goal] += self.credit*earned
            if goal == 0:
                self.native_moves += moved


class SuspensionIsolation(MeasurementLots):
    """Use noisy phase samples to choose a counterforce for a continuous suspension."""

    lots, width_steps, commit = 3, 27, 23
    horizon, baseline, ceiling = lots*width_steps+1, .224, .974
    queries = 4, 7, 10, 13, 16, 19
    accuracy = .860

    def sample_times(self):
        if self.rng.getrandbits(1):
            return self.queries
        return self.queries[1:]

    def lot_setup(self):
        self.load = self.rng.randrange(3)

    def settle(self, edited):
        energies = tuple(suspension_work(self.signal, self.calibration, self.load, command, edited) for command in range(2))
        low, high = min(energies), max(energies)
        fraction = (energies[self.pending]-low)/(high-low)
        self.total[0] += self.credit*(1.-fraction)
        self.total[1] += self.credit*fraction


class SourceCorrelatedReports(MeasurementLots):
    """Distinguish independent evidence from retransmissions of one source."""

    lots, width_steps, commit = 3, 29, 25
    horizon, baseline, ceiling = lots*width_steps+1, .233, .983
    queries = 4, 7, 10, 13, 16, 19, 22
    accuracy = .862
    rates = (.99955, .00019, .00017, .00009)

    def lot_setup(self):
        self.cluster_left = bool(self.rng.getrandbits(1))

    def sample(self, index, edited):
        repeated = index < 3 if self.cluster_left else index >= 4
        representative = 0 if self.cluster_left else 4
        error = self.noise[representative if repeated and edited else index] >= self.accuracy
        return 2*int(repeated)+(self.signal ^ self.calibration ^ error)

    def settle(self, edited):
        self.total[self.pending ^ self.signal] += self.credit

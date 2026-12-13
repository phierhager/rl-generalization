"""Native quadruped contact, membrane transport, and conditional inspection."""

from functools import cache
from math import cos, pi, sin
from pathlib import Path

import numpy as np

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


ANT_LEFT = np.array((.8, -.6, -.8, .6, .8, -.6, -.8, .6))
ANT_RIGHT = ANT_LEFT[[2, 3, 0, 1, 6, 7, 4, 5]]*np.array((-1, 1, -1, 1, -1, 1, -1, 1))


@cache
def ant_model():
    import gymnasium
    import mujoco

    native = Path(gymnasium.__file__).parent/'envs'/'mujoco'/'assets'/'ant.xml'
    return mujoco.MjModel.from_xml_path(str(native))


@cache
def native_ant_run(turned, offset, scouted, burst, changed):
    """Replay the stock quadruped's contacts for a stance probe and one motor burst."""
    import mujoco

    model = ant_model()
    model.opt.gravity[2] = -10.4 if changed else -9.81
    state = mujoco.MjData(model)
    heading = turned*pi+offset*.012
    state.qpos[3:7] = cos(heading/2), 0., 0., sin(heading/2)
    mujoco.mj_forward(model, state)
    if scouted:
        state.ctrl[:] = np.abs(ANT_LEFT)*.04
        mujoco.mj_step(model, state, nstep=4)
    orientation = int(state.xmat[model.body('torso').id, 0] < 0.)
    if burst is None:
        return orientation, 0., 0
    if changed:
        state.ctrl[:] = 0.
        mujoco.mj_step(model, state, nstep=4)
    state.ctrl[:] = ANT_LEFT if burst == SECURE else ANT_RIGHT
    movements = 0
    for _ in range(8):
        previous = state.qpos[1]
        mujoco.mj_step(model, state, nstep=5)
        movements += abs(state.qpos[1]-previous) >= .0005
    displacement = round(float(state.qpos[1]), 10) if state.qpos[2] >= .35 else 0.
    return orientation, displacement, movements


class NativeAntScout(LateProtectedProcess):
    """Expose the native torso heading briefly before an irreversible contact burst."""

    lots, width_steps, decision = 4, 19, 13
    horizon, baseline, ceiling = lots*width_steps+1, .214, .964
    actions = KEEP, FAST, SECURE, REVERSE
    rates = (.99948, .00021, .00022, .00009)
    PROBE, READOUT, COMMIT = 1, 4, 23

    def initialize(self):
        self.total = [0., 0.]
        self.native_moves = 0
        self.refresh()

    def refresh(self):
        self.turn = self.rng.getrandbits(1)
        self.offset = self.rng.randrange(-6, 7)
        self.delay = 4+self.rng.getrandbits(1)
        self.credit = self.rng.uniform(.96, 1.)
        self.readout, self.readout_at, self.scouted, self.pending = None, None, False, None

    def observe(self, law, active):
        step = self.age % self.width_steps
        if step == 0:
            return self.PROBE
        if step == self.decision:
            return self.COMMIT
        if self.readout is not None and step == self.readout_at:
            return self.READOUT+(self.readout ^ int(law == 'observation' and active))
        return 0

    def update(self, command, law, active):
        step = self.age % self.width_steps
        changed = law == 'dynamics' and active
        if step == 0 and command == FAST:
            self.readout, _, _ = native_ant_run(self.turn, self.offset, True, None, changed)
            self.readout_at = self.delay+int(changed)
            self.scouted = True
        if step == self.decision and command in DRIVE:
            _, self.pending, moved = native_ant_run(self.turn, self.offset, self.scouted, command, changed)
            self.native_moves += moved
        if step == self.width_steps-1:
            if self.pending is not None:
                for channel, sign in enumerate((1, -1)):
                    reached = min(1., max(0., (sign*self.pending-.02)/.085))
                    self.total[channel] += self.credit*reached
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots


class MembraneSeparation(LateProtectedProcess):
    """Use active conductivity and density readings before collecting mixed permeate."""

    lots, width_steps, decision = 4, 23, 19
    horizon, baseline, ceiling = lots*width_steps+1, .226, .976
    actions = KEEP, FAST, SECURE, REVERSE
    rates = (.99949, .00022, .00020, .00009)
    PROBES, READOUTS, COMMIT = (1, 2), (40, 70), 23

    def initialize(self):
        self.total = [0., 0.]
        self.refresh()

    def refresh(self):
        self.feed = tuple(self.rng.choice((-1, 1))*self.rng.uniform(.22, .31) for _ in self.PROBES)
        self.ionic, self.density = self.feed
        self.pressure = self.rng.uniform(.45, .56)
        self.second = self.rng.randrange(6, 9)
        self.delays = self.rng.randrange(2, 5), self.rng.randrange(2, 5)
        self.disturbance = tuple(self.rng.uniform(-.008, .008) for _ in range(self.width_steps))
        self.credit = self.rng.uniform(.96, 1.)
        self.readings = [None, None]
        self.reverse_flow, self.pending = False, None

    def encode(self, role, value, edited):
        level = min(8, max(0, round(4+12*value)))
        return self.READOUTS[role] + (18-level if edited else level)

    def observe(self, law, active):
        step = self.age % self.width_steps
        if step == 0:
            return self.PROBES[0]
        if step == self.second:
            return self.PROBES[1]
        if step == self.decision:
            return self.COMMIT
        for role, sample in enumerate(self.readings):
            if sample is not None and sample[0] == step:
                return self.encode(role, sample[1], law == 'observation' and active)
        return 0

    def update(self, command, law, active):
        step = self.age % self.width_steps
        changed = law == 'dynamics' and active
        if command == FAST and step == 0:
            self.readings[0] = step+self.delays[0], self.ionic
            self.pressure += .18
        if command == FAST and step == self.second:
            self.readings[1] = step+self.delays[1]+int(changed), self.density
            self.reverse_flow = changed
            self.pressure += .24
        flux = max(.02, self.pressure-.35*(self.ionic-self.density)**2)
        transfer = .045*flux*(self.ionic-self.density)
        noise = self.disturbance[step]
        self.ionic += .19*(self.feed[0]-self.ionic)-transfer+noise
        self.density += .23*(self.feed[1]-self.density)+transfer-.7*noise
        self.pressure += .18*(.51-self.pressure)-.04*flux
        if step == self.decision and command in DRIVE:
            polarity = int((self.ionic > 0.) != (self.density > 0.)) ^ self.reverse_flow
            self.pending = DRIVE.index(command) ^ polarity
        if step == self.width_steps-1:
            if self.pending is not None:
                yield_fraction = min(1., .97+.05*flux)
                self.total[self.pending] += self.credit*yield_fraction
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots


class ConditionalInspection(LateProtectedProcess):
    """A first readout determines which of two later inspections resolves the defect."""

    lots, width_steps, decision = 4, 23, 19
    horizon, baseline, ceiling = lots*width_steps+1, .235, .985
    actions = KEEP, FAST, SECURE, REVERSE
    rates = (.99946, .00023, .00022, .00009)
    PROBE, ANALYZE, COMMIT = 1, 2, 23
    KEY, RESULT = 5, 15

    def initialize(self):
        self.total = [0., 0.]
        self.refresh()

    def refresh(self):
        self.key = self.rng.getrandbits(1)
        self.defect = self.rng.getrandbits(1)
        self.decoy = self.rng.getrandbits(1)
        self.clock = self.rng.randrange(6, 9)
        self.delays = self.rng.randrange(2, 5), self.rng.randrange(2, 5)
        self.credit = self.rng.uniform(.96, 1.)
        self.measured_key, self.result, self.result_at, self.pending = False, None, None, None

    def observe(self, law, active):
        step = self.age % self.width_steps
        if step == 0:
            return self.PROBE
        if step == self.clock:
            return self.ANALYZE
        if step == self.decision:
            return self.COMMIT
        if self.measured_key and step == self.delays[0]:
            return self.KEY+(self.key ^ int(law == 'observation' and active))
        if self.result is not None and step == self.result_at:
            return self.RESULT+self.result
        return 0

    def update(self, command, law, active):
        step = self.age % self.width_steps
        changed = law == 'dynamics' and active
        if command == FAST and step == 0:
            self.measured_key = True
        if command in DRIVE and step == self.clock:
            matched = DRIVE.index(command) == (self.key ^ int(changed))
            self.result = (self.key ^ self.defect) if matched else self.decoy
            self.result_at = step+self.delays[1]+int(changed)
        if command in DRIVE and step == self.decision:
            self.pending = DRIVE.index(command) ^ self.defect
        if step == self.width_steps-1:
            if self.pending is not None:
                self.total[self.pending] += self.credit
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots

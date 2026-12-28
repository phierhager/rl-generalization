"""Native humanoid contact, nonlinear wind deposition, and sequential noisy sensing."""

from functools import cache
from math import cos, pi, sin
from pathlib import Path

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


@cache
def humanoid_asset():
    import gymnasium

    return Path(gymnasium.__file__).parent/'envs'/'mujoco'/'assets'/'humanoidstandup.xml'


@cache
def humanoid_model(edited):
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(humanoid_asset()))
    if edited:
        model.opt.gravity[2] *= 1.05
        model.geom_friction[:, 0] *= .88
    return model


@cache
def humanoid_response(facing, offset, surveyed, drive, edited):
    import mujoco

    model = humanoid_model(edited)
    data = mujoco.MjData(model)
    yaw = facing*pi+.013*offset
    data.qpos[3:7] = cos(yaw/2), 0., 0., sin(yaw/2)
    mujoco.mj_forward(model, data)
    torso = model.body('torso').id
    initial_y = data.xpos[torso, 1]
    if surveyed:
        data.ctrl[0] = .035
        mujoco.mj_step(model, data, nstep=6)
    heading = int(data.xmat[torso, 0] < 0.)
    if drive is None:
        return heading, 0., 0., 0
    data.ctrl[[0, 5, 6, 9, 10]] = .20, -.25, .30, -.25, .30
    direction = -1. if drive == SECURE else 1.
    data.ctrl[[2, 3, 7, 11, 12, 14, 15]] = tuple(direction*x for x in (.30, .27, .25, .30, .15, .30, .15))
    moved = 0
    for _ in range(7):
        previous = data.xpos[torso, 1]
        mujoco.mj_step(model, data, nstep=5)
        moved += abs(data.xpos[torso, 1]-previous) > .00025
    data.ctrl[:] = 0.
    mujoco.mj_step(model, data, nstep=4+int(edited))
    displacement = round(float(data.xpos[torso, 1]-initial_y), 10)
    height = round(float(data.xpos[torso, 2]), 10)
    return heading, displacement, height, moved


class NativeHumanoidTransfer(LateProtectedProcess):
    """Lift and shift a prone body into the selected side of its support area."""

    lots, width_steps, commit = 4, 21, 14
    horizon, baseline, ceiling = lots*width_steps+1, .214, .964
    actions = KEEP, FAST, SECURE, REVERSE
    rates = (.99955, .00019, .00018, .00008)
    PROBE, HEADING, COMMIT = 1, 40, 11

    def initialize(self):
        self.total = [0., 0.]
        self.native_moves = 0
        self.refresh()

    def refresh(self):
        self.facing = self.rng.getrandbits(1)
        self.offset = self.rng.randrange(-4, 5)
        self.credit = self.rng.uniform(.981, 1.)
        self.delay = self.rng.randrange(2, 5)
        self.surveyed, self.heading_at, self.pending = False, None, None

    def observe(self, law, active):
        age = self.age % self.width_steps
        if age == 0:
            return self.PROBE
        if age == self.commit:
            return self.COMMIT
        if age == self.heading_at:
            heading = humanoid_response(self.facing, self.offset, True, None, law == 'dynamics' and active)[0]
            return self.HEADING+(heading ^ int(law == 'observation' and active))
        return 0

    def update(self, command, law, active):
        age = self.age % self.width_steps
        edited = law == 'dynamics' and active
        if age == 0 and command == FAST:
            self.surveyed, self.heading_at = True, self.delay+int(edited)
        if age == self.commit and command in DRIVE:
            _, shift, height, moves = humanoid_response(self.facing, self.offset, self.surveyed, command, edited)
            self.pending = shift, height
            self.native_moves += moves
        if age == self.width_steps-1:
            if self.pending is not None:
                shift, height = self.pending
                lift = min(1., max(0., (height-.135)/.035))
                for index, direction in enumerate((1., -1.)):
                    displacement = min(1., max(0., (direction*shift-.007)/.022))
                    self.total[index] += self.credit*lift*displacement
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots


WINDS = (-1.2, -.45, .45, 1.2)
RELEASE_SPEED = {SECURE: -.47, FAST: 0., REVERSE: .47}


def flight(winds, release_speed, edited):
    """Integrate a descending payload through two layers with quadratic air drag."""
    lateral, velocity, altitude, vertical = 0., release_speed, 1., -.10
    for _ in range(45):
        if altitude <= 0.:
            break
        layer = int(altitude < .51)
        wind = -winds[layer] if edited else winds[layer]
        relative = wind-velocity
        velocity += .12*.51*relative*abs(relative)
        lateral += .12*velocity
        vertical -= .12*(.64-.10*vertical**2)
        altitude += .12*vertical
    return lateral


@cache
def landing_offsets(winds, edited):
    return {command: abs(flight(winds, speed, edited)) for command, speed in RELEASE_SPEED.items()}


def release_command(winds, edited, outward=False):
    offsets = landing_offsets(winds, edited)
    select = max if outward else min
    return select(offsets, key=offsets.__getitem__)


class LayeredWindDeposition(LateProtectedProcess):
    """Commit a payload to an uncorrectable descent after two upstream readings."""

    lots, width_steps, commit = 4, 22, 16
    horizon, baseline, ceiling = lots*width_steps+1, .228, .978
    actions = KEEP, FAST, SECURE, REVERSE
    rates = (.99948, .00022, .00020, .00010)
    UPSTREAM, LOWER, COMMIT = 1, 2, 11
    VALUES = 30, 50

    def initialize(self):
        self.total = [0., 0.]
        self.refresh()

    def refresh(self):
        self.winds = tuple(self.rng.choice(WINDS) for _ in range(2))
        self.delays = self.rng.randrange(2, 5), self.rng.randrange(2, 5)
        self.lower_at = self.rng.randrange(7, 10)
        self.credit = self.rng.uniform(.983, 1.)
        self.readings = [None, None]
        self.release = None

    def observe(self, law, active):
        age = self.age % self.width_steps
        cues = {0: self.UPSTREAM, self.lower_at: self.LOWER, self.commit: self.COMMIT}
        if age in cues:
            return cues[age]
        for index, time in enumerate(self.readings):
            if age == time:
                value = WINDS.index(self.winds[index])
                return self.VALUES[index]+(7-value if law == 'observation' and active else value)
        return 0

    def update(self, command, law, active):
        age = self.age % self.width_steps
        edited = law == 'dynamics' and active
        if command == FAST and age in (0, self.lower_at):
            index = int(age == self.lower_at)
            self.readings[index] = age+self.delays[index]+int(index and edited)
        if age == self.commit and command in RELEASE_SPEED:
            self.release = command
        if age == self.width_steps-1:
            if self.release is not None:
                offsets = landing_offsets(self.winds, edited)
                bottom, top = min(offsets.values()), max(offsets.values())
                outward = (offsets[self.release]-bottom)/(top-bottom)
                self.total[0] += self.credit*(1.-outward)
                self.total[1] += self.credit*outward
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots


class NoisySampleIntegration(LateProtectedProcess):
    """Combine noisy repeated reports before making a single irreversible classification."""

    lots, width_steps, commit = 4, 25, 22
    horizon, baseline, ceiling = lots*width_steps+1, .237, .987
    actions = KEEP, FAST, SECURE, REVERSE
    rates = (.99944, .00024, .00022, .00010)
    CALIBRATE, QUERY, COMMIT = 1, 2, 11
    POLARITY, REPORT = 30, 50
    queries = 5, 8, 11, 14, 17
    accuracy = .835

    def initialize(self):
        self.total = [0., 0.]
        self.refresh()

    def refresh(self):
        self.latent = self.rng.getrandbits(1)
        self.polarity = self.rng.getrandbits(1)
        self.noise = tuple(self.rng.random() for _ in self.queries)
        self.delays = tuple(self.rng.randrange(1, 3) for _ in self.queries)
        self.credit = self.rng.uniform(.986, 1.)
        self.calibrated, self.reports, self.pending = False, {}, None

    def observe(self, law, active):
        age = self.age % self.width_steps
        if age == 0:
            return self.CALIBRATE
        if age in self.queries:
            return self.QUERY
        if age == self.commit:
            return self.COMMIT
        masked = law == 'observation' and active
        if age == 2 and self.calibrated:
            return self.POLARITY+(3-self.polarity if masked else self.polarity)
        if age in self.reports:
            vote = self.reports[age]
            return self.REPORT+(5-vote if masked else vote)
        return 0

    def update(self, command, law, active):
        age = self.age % self.width_steps
        if command == FAST and age == 0:
            self.calibrated = True
        if command == FAST and age in self.queries:
            index = self.queries.index(age)
            edited = law == 'dynamics' and active
            error = self.noise[index] >= self.accuracy-.012*int(edited)
            self.reports[age+self.delays[index]] = self.latent ^ self.polarity ^ int(edited) ^ error
        if age == self.commit and command in DRIVE:
            self.pending = DRIVE.index(command) ^ self.latent
        if age == self.width_steps-1:
            if self.pending is not None:
                self.total[self.pending] += self.credit
            self.refresh()
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/self.lots

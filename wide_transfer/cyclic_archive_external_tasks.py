"""Native communication, flywheel regeneration, and differential leak isolation."""

from math import sqrt

import numpy as np

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


SIGNALS = FAST, SECURE, REVERSE
DIRECTIONS = np.array(((1., 0.), (-.5, sqrt(3.)/2), (-.5, -sqrt(3.)/2)))


class NativeSpeakerListener(LateProtectedProcess):
    """Use the native speaker's channel and a separately controlled listener."""

    rounds, window = 4, 20
    horizon, baseline, ceiling = rounds*window+1, .222, .972
    actions = KEEP, *SIGNALS
    rates = (.99950, .00021, .00020, .00009)
    CUE, MESSAGE = 1, 4

    def __init__(self, seed, law):
        from mpe2.simple_speaker_listener.simple_speaker_listener import Scenario

        super().__init__(seed, law)
        self.scenario = Scenario()
        self.world = self.scenario.make_world()
        self.speaker, self.listener = self.world.agents

    def initialize(self):
        self.credit = self.native_moves = 0
        self.reset_round()

    def reset_round(self):
        self.scenario.reset_world(self.world, np.random.default_rng(self.rng.getrandbits(32)))
        self.listener.state.p_pos[:] = tuple(self.rng.uniform(-.012, .012) for _ in range(2))
        for landmark, direction in zip(self.world.landmarks, DIRECTIONS, strict=True):
            landmark.state.p_pos[:] = direction*self.rng.uniform(.63, .66)
        self.message = np.zeros(len(SIGNALS))

    def observe(self, regime, active):
        step = self.age % self.window
        revised = regime == 'observation' and active
        if step < 2:
            color = int(np.argmax(self.scenario.observation(self.speaker, self.world)))
            return self.CUE + (color + revised) % len(SIGNALS)
        if step < 6 and np.any(self.speaker.state.c):
            symbol = int(np.argmax(self.speaker.state.c))
            return self.MESSAGE + (symbol + revised) % len(SIGNALS)
        if step >= 6:
            pos = self.listener.state.p_pos
            x, y = (min(8, max(0, round(float(coordinate)*4)+4)) for coordinate in pos)
            return 7 + 9*(8-x if revised else x) + y
        return 0

    def update(self, command, regime, active):
        step = self.age % self.window
        dynamics = regime == 'dynamics' and active
        if step < 2 and command in SIGNALS:
            # The action edit swaps the listener's thrust, leaving the speaker's alphabet intact.
            symbol = DRIVE[command == SECURE] if regime == 'actions' and active and command in DRIVE else command
            self.message[:] = 0.
            self.message[SIGNALS.index(symbol)] = 1.
        self.speaker.action.u = np.zeros(2)
        self.speaker.action.c = self.message if 2+dynamics <= step <= 3+dynamics else np.zeros(len(SIGNALS))
        self.listener.action.u = 6.*DIRECTIONS[SIGNALS.index(command)] if step >= 6 and command in SIGNALS else np.zeros(2)
        self.listener.action.c = np.zeros(len(SIGNALS))
        self.world.damping = .40 if dynamics else .25
        before = self.listener.state.p_pos.copy()
        self.world.step()
        self.native_moves += bool(np.linalg.norm(self.listener.state.p_pos-before) > .012)
        self.fault(command)
        if step == self.window-1:
            goal = self.speaker.goal_b
            if regime == 'objective' and active:
                index = self.world.landmarks.index(goal)
                self.speaker.goal_b = self.world.landmarks[(index+1) % len(SIGNALS)]
            try:
                distance_squared = -float(self.scenario.reward(self.listener, self.world))
            finally:
                self.speaker.goal_b = goal
            self.credit += max(0., 1.-distance_squared/.25)
            if self.age+2 < self.horizon:
                self.reset_round()

    def quality(self, _regime, _active):
        return self.credit/self.rounds


INTERMITTENT_LOAD = (0, 1, 1, 1, 1, 1, 0, -1, -1, -1, -1, -1)
EXTENDED_LOAD = (1, 1, 1, 1, 1, 1, -1, -1, -1, -1, -1, -1)
TORQUE = {KEEP: 0, SECURE: -1, REVERSE: 1}


class FlywheelRegeneration(LateProtectedProcess):
    """Regenerate work from a flywheel subject to inertia and switching heat."""

    horizon, baseline, ceiling = 73, .226, .976
    rates = (.99950, .00020, .00021, .00009)

    def initialize(self):
        self.phase = self.rng.randrange(len(INTERMITTENT_LOAD))
        self.speed = self.rng.uniform(.96, 1.04)
        self.heat = self.available = 0.
        self.applied = KEEP
        self.recovered = [0., 0.]

    def observe(self, regime, active):
        phase = self.phase
        speed = min(3, max(0, int((self.speed-.85)*12)))
        if regime == 'observation' and active:
            phase, speed = (phase+5) % len(INTERMITTENT_LOAD), 1
        return 4*phase+speed

    def update(self, command, regime, active):
        extended = regime == 'dynamics' and active
        load = EXTENDED_LOAD[(self.phase+3) % len(EXTENDED_LOAD)] if extended else INTERMITTENT_LOAD[self.phase]
        braking = TORQUE[self.applied]
        change = command != self.applied
        self.speed = min(1.2, max(.8, self.speed + .18*(1.-self.speed) + .008*abs(load)
                                  - .009*abs(braking) + self.rng.uniform(-.011, .011)))
        work = abs(load)*(.65+.15*self.speed)
        self.available += work
        if braking and load:
            self.recovered[int(braking != load)] += work*(1.-.045*self.heat)
        self.heat = .78*self.heat + .020*abs(braking) + .095*change + .055*(braking != 0 and load == 0)
        self.phase = (self.phase+1) % len(INTERMITTENT_LOAD)
        self.applied = command
        self.fault(command)

    def quality(self, regime, active):
        return self.recovered[int(regime == 'objective' and active)]/self.available


class DifferentialLeakIsolation(LateProtectedProcess):
    """Actively cancel a hidden common offset before a delayed containment decision."""

    jobs, window, commitment = 4, 18, 16
    horizon, baseline, ceiling = jobs*window+1, .232, .982
    actions = KEEP, SECURE, REVERSE, FAST
    rates = (.99946, .00023, .00022, .00009)
    CALIBRATE, PULSE, COMMIT = 1, 2, 24
    OFFSETS = 4, 14

    def initialize(self):
        self.accrued = [0., 0.]
        self.refresh()

    def refresh(self):
        self.background = self.rng.randint(-3, 3) + self.rng.uniform(-.10, .10)
        self.side = self.rng.choice((-1, 1))
        self.delivery = 3+self.rng.getrandbits(1), 8+self.rng.getrandbits(1)
        self.credit = self.rng.uniform(.95, .99)
        self.signals = [None, None]
        self.pending = None

    def observe(self, regime, active):
        step = self.age % self.window
        if step < 2:
            return self.CALIBRATE
        if 5 <= step < 7:
            return self.PULSE
        if step == self.commitment:
            return self.COMMIT
        changed = regime == 'dynamics' and active
        for index, reading in enumerate(self.signals):
            if reading is not None and step == self.delivery[index]+int(changed and index == 1):
                observed = -reading if regime == 'observation' and active else reading
                return self.OFFSETS[index] + 4 + observed
        return 0

    def update(self, command, regime, active):
        step = self.age % self.window
        if command == FAST:
            if step < 2 and self.signals[0] is None:
                self.signals[0] = round(self.background+self.rng.uniform(-.21, .21))
            elif 5 <= step < 7 and self.signals[1] is None:
                self.side *= -1
                polarity = -1 if regime == 'dynamics' and active else 1
                self.signals[1] = round(self.background+self.side*polarity+self.rng.uniform(-.21, .21))
        if step == self.commitment and command in DRIVE:
            self.pending = int((command == REVERSE) != (self.side > 0))
        if step == self.window-1:
            if self.pending is not None:
                self.accrued[self.pending] += self.credit
            self.refresh()
        self.fault(command)

    def quality(self, regime, active):
        return self.accrued[int(regime == 'objective' and active)]/self.jobs

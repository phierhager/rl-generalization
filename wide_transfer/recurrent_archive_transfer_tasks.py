"""Native cargo carriage, delayed ion diffusion, and renewed key matching."""

from math import sin

from wide_transfer.lease_retention_tasks import DRIVE, encode
from wide_transfer.recurrent_screen_tasks import ScopedProcess
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE


class NativeCargoCarriage(ScopedProcess):
    """Control two native walkers supporting an unpowered package through contact."""

    horizon, baseline, ceiling = 84, .23, .98
    rates = (.99967, .00013, .00013, .00007)

    def __init__(self, seed, law):
        import numpy as np
        from gymnasium.envs.box2d.bipedal_walker import BipedalWalkerHeuristics
        from pettingzoo.sisl.multiwalker.multiwalker_base import MultiWalkerEnv

        super().__init__(seed, law)
        self.new_gait = BipedalWalkerHeuristics
        self.native = MultiWalkerEnv(n_walkers=2, terrain_length=36, remove_on_fall=False,
                                     max_cycles=self.horizon)
        self.zero_torque = np.zeros(4)

    def initialize(self):
        if self.native.terrain is not None:
            self.native._destroy()
        self.native._seed(self.rng.getrandbits(32))
        self.native.reset()
        self.gaits = (self.new_gait(), self.new_gait())
        for gait in self.gaits:
            gait.a = self.zero_torque.copy()
            gait.SPEED = .24
        self.origin = self.native.package.position.x
        self.progress = self.max_angle = 0.
        self.moved = self.streak = self.native_frames = 0
        self.engaged = self.fallen = False
        self.heavy = False

    def observe(self, regime, active):
        angle = self.native.package.angle
        tilt = 1 if angle < -.12 else 2 if angle > .12 else 0
        distance = min(3, max(0, int(self.progress / .36)))
        if regime == 'observation' and active:
            distance = int(distance >= 2)
        return 1 + tilt + 3 * distance + 12 * int(self.fallen)

    def torque(self, command, index):
        reading = self.native.last_obs[index]
        stride = self.gaits[index].step_heuristic(reading)
        if command == SECURE:
            return stride * (.25 if self.age % 5 == 0 else .98)
        if command == REVERSE:
            left_hip, left_knee, right_hip, right_knee = range(4)
            brace = self.zero_torque.copy()
            brace[left_hip] = -.45 * reading[4] - .25 * reading[5]
            brace[left_knee] = -.38 - reading[6] - .22 * reading[7]
            brace[right_hip] = -.45 * reading[9] - .25 * reading[10]
            brace[right_knee] = -.38 - reading[11] - .22 * reading[12]
            return brace.clip(-1., 1.)
        return self.zero_torque

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        if not self.fallen:
            if altered != self.heavy:
                self.native.world.gravity = (0., -10.35 if altered else -10.)
                self.heavy = altered
            before = self.native.package.position.x
            for index in range(2):
                self.native.step(self.torque(command, index), index, index == 1)
            after = self.native.package.position.x
            self.progress = after - self.origin
            self.max_angle = max(self.max_angle, abs(self.native.package.angle))
            moved = after - before > 1e-5
            self.moved += int(moved)
            self.streak = self.streak + 1 if moved else 0
            self.native_frames = max(self.native_frames, self.streak)
            self.fallen = any(self.native.last_dones)
            self.engaged |= command in DRIVE
        if altered and command in DRIVE:
            self.expose(command, False, 4, late_fault=self.late_echo(command, 18, 36))

    def quality(self, regime, active):
        if self.fallen or not self.engaged:
            return 0.
        delicate = regime == 'objective' and active
        target, tolerance = (1.02, .15) if delicate else (.96, .23)
        stability = max(0., 1. - 3. * max(0., self.max_angle - tolerance))
        return min(1., max(0., self.progress / target)) * stability

    def close(self):
        self.native._destroy()
        self.native.close()


class IonDiffusion(ScopedProcess):
    """Charge a two-compartment cell without permanent surface plating."""

    horizon, baseline, ceiling = 76, .234, .984
    rates = (.99962, .00014, .00016, .00008)
    warmup = 6

    def initialize(self):
        self.surface = self.rng.uniform(.29, .31)
        self.core = self.rng.uniform(.19, .22)
        self.heat = self.rng.uniform(.08, .12)
        self.phase = self.rng.uniform(0., 6.)
        self.plating = 0.
        self.pipeline = [0.] * 3
        self.engaged = False

    def observe(self, regime, active):
        if self.age < self.warmup:
            return 0
        band = min(15, int(self.surface * 16))
        thermal = int(self.heat >= .45 and not (regime == 'observation' and active))
        return 1 + band + 16 * thermal + 32 * int(self.plating > .03)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        current = self.pipeline.pop(0)
        self.pipeline.append(1. if command == SECURE else .55 if command == REVERSE else 0.)
        self.engaged |= current > 0.
        diffusion = (.038 if altered else .21) * (self.surface - self.core)
        incoming = .021 * current * (1. - .28 * self.plating)
        ambient = .05 + .07 * sin(.15 * self.age + self.phase)
        self.heat = .87 * self.heat + .13 * max(0., ambient + .64 * current ** 2)
        threshold = .64 - .13 * self.heat if altered else .92 - .05 * self.heat
        plated = .22 * max(0., self.surface - threshold) * current
        self.plating = min(1., self.plating + plated)
        self.surface = min(1.08, self.surface + incoming - diffusion - .16 * plated)
        self.core = min(1.02, self.core + .52 * diffusion)
        if altered and command in DRIVE:
            self.expose(command, False, 5, late_fault=self.late_echo(command, 18, 36))

    def quality(self, regime, active):
        if not self.engaged:
            return 0.
        reserve = self.core - .22
        accessible = self.surface - .30
        sustained = regime == 'objective' and active
        service = max(0., reserve + (.26 if sustained else .48) * accessible)
        return min(1., service * (1. - self.plating) ** 2 / .36)


class RenewedKeyMatching(ScopedProcess):
    """Route stochastic requests using two independently refreshed latent keys."""

    horizon, baseline, ceiling = 73, .238, .988
    rates = (.99964, .00014, .00014, .00008)
    request_start, request_end = 17, 60
    FIRST, SECOND, REQUEST = 1, 2, 3

    def initialize(self):
        self.refresh = {}
        for kind, schedule in ((self.FIRST, (4, 19, 37, 53)), (self.SECOND, (8, 25, 41, 56))):
            for index, nominal in enumerate(schedule):
                when = nominal + (self.rng.randrange(3) if index else 0)
                self.refresh[when] = kind, self.rng.randrange(2)
        self.keys = [0, 0]
        self.classes = [self.rng.randrange(3) for _ in range(self.horizon)]
        self.amount = [self.rng.uniform(.68, 1.) if self.rng.random() >= .06 else 0.
                       for _ in range(self.horizon)]
        self.pending = []
        self.saved = [0., 0.]
        self.capacity = sum(self.amount[age] for age in range(self.request_start, self.request_end)
                            if age not in self.refresh)

    def observe(self, regime, active):
        if self.age in self.refresh:
            return encode(*self.refresh[self.age], 0)
        if self.request_start <= self.age < self.request_end:
            detail = min(3, len(self.pending))
            if regime == 'observation' and active:
                detail = int(detail > 0)
            return encode(self.REQUEST, self.classes[self.age], detail)
        return 0

    @staticmethod
    def grade(keys, request, priority):
        first, second = keys
        return first ^ second ^ int(request == (2 if priority else 1))

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        cue = self.refresh.get(self.age)
        if cue is not None:
            kind, key = cue
            self.keys[kind-1] = key
        elif self.request_start <= self.age < self.request_end and command in DRIVE:
            chosen = int(command == REVERSE)
            amount = self.amount[self.age]
            kind = self.classes[self.age]
            grades = tuple(amount if chosen == self.grade(self.keys, kind, priority) else 0.
                           for priority in (False, True))
            self.pending.append((self.age + (10 if altered else 5), grades))
        while self.pending and self.pending[0][0] <= self.age:
            _, grades = self.pending.pop(0)
            for index, value in enumerate(grades):
                self.saved[index] += value
        if altered and command in DRIVE:
            self.expose(command, False, 5, late_fault=self.late_echo(command, 18, 36))

    def quality(self, regime, active):
        return min(1., self.saved[int(regime == 'objective' and active)] / self.capacity) if self.capacity else 0.

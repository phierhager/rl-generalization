"""Four external mechanisms with protected arbitrary-time edits."""

from functools import cache
from math import exp, tanh

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


BRAKE = 'continuous_eddy_brake_with_thermal_fade'
OSCILLATOR = 'stochastic_censored_frequency_switching'
LAMINATE = 'irreversible_phase_cancelling_laminate'
NATIVE = 'native_sheriff_active_inspection'
REFUSAL = 'laminate_with_unattested_retreat'
NOMINATIONS = {BRAKE: 'dynamics', OSCILLATOR: 'observation', LAMINATE: 'objective', NATIVE: 'actions'}
COMMANDS = KEEP, SECURE, REVERSE, FAST


class EddyBrake(PublicReadout):
    """Regulate continuous rotor velocity with stored flux and heat-dependent damping."""

    horizon, baseline, ceiling = 145, .227, .977
    rates = .99953, .00019, .00018, .00010
    scale, offset, modulus = 59, 1177, 1_000_003
    target_speeds = (-.33, .0, .33)
    drive = {KEEP: 0., SECURE: -.85, REVERSE: .85, FAST: .30}
    size, flux_size, heat_size = 51, 21, 11

    def initialize(self):
        self.velocity = self.rng.uniform(-.22, .22)
        self.flux, self.heat, self.credit = 0., .08, 0.
        self.engaged = False
        target = self.rng.randrange(len(self.target_speeds))
        self.stream = []
        for _ in range(self.horizon):
            if self.rng.random() < .09:
                target = self.rng.randrange(len(self.target_speeds))
            self.stream.append((target, self.rng.uniform(-.011, .011), self.rng.uniform(.987, 1.)))

    @classmethod
    def response(cls, velocity, flux, heat, command, law, noise=0.):
        drive = cls.drive[command]
        flux = .76 * flux + .24 * tanh(1.2 * drive)
        coupling = .52 if law == 'dynamics' else .30
        damping = .08 + coupling * flux ** 2 / (1. + 2.7 * heat)
        velocity = clip((1. - damping) * velocity + .29 * drive + .085 * flux + noise, -1.1, 1.1)
        heat = clip(.955 * heat + .10 * (abs(velocity) * flux) ** 2 + .014 * abs(drive))
        return velocity, flux, heat

    def observe(self, regime, active):
        target, _, _ = self.stream[self.age]
        velocity = quantize(self.velocity, self.size, -1.1, 1.1)
        flux = quantize(self.flux, self.flux_size, -1., 1.)
        heat = quantize(self.heat, self.heat_size)
        raw = ((target * self.size + velocity) * self.flux_size + flux) * self.heat_size + heat
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        target, noise, grade = self.stream[self.age]
        self.velocity, self.flux, self.heat = self.response(self.velocity, self.flux, self.heat, command, law, noise)
        goal = self.target_speeds[(target + (law == 'objective')) % len(self.target_speeds)]
        self.credit += grade * exp(-2.4 * (self.velocity - goal) ** 2 - .013 * self.heat)
        self.engaged |= command != KEEP
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1) if self.engaged else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        code, heat = divmod(reading, cls.heat_size)
        code, flux = divmod(code, cls.flux_size)
        target, velocity = divmod(code, cls.size)
        goal = cls.target_speeds[(target + (law == 'objective')) % len(cls.target_speeds)]
        state = 2.2 * velocity / (cls.size - 1) - 1.1, 2. * flux / (cls.flux_size - 1) - 1., heat / (cls.heat_size - 1)

        def loss(command):
            speed, field, temperature = cls.response(*state, command, law)
            second = min((cls.response(speed, field, temperature, next_command, law)[0] - goal) ** 2
                         for next_command in COMMANDS)
            return (speed - goal) ** 2 + .32 * second + .008 * temperature

        return min(COMMANDS, key=loss)


class FrequencySwitching(PublicReadout):
    """Resolve a hidden oscillator frequency from censored one-bit phase observations."""

    lots, period, cycle = 8, 19, 16
    horizon, baseline, ceiling = lots * period + 1, .232, .982
    rates = .99953, .00019, .00018, .00010
    scale, offset, modulus = 47, 113, 1009
    shift, dropout = .012, .08
    labels = SECURE, REVERSE

    def initialize(self):
        self.modes = [self.rng.getrandbits(1) for _ in range(self.lots)]
        self.starts = [self.rng.randrange(self.cycle) for _ in self.modes]
        self.deadlines = [self.rng.randrange(13, 18) for _ in self.modes]
        self.events = [(self.rng.random(), self.rng.random(), self.rng.uniform(.987, 1.))
                       for _ in range(self.horizon)]
        self.phase, self.report, self.credit, self.bound = self.starts[0], 0, 0., False

    @classmethod
    def speed(cls, mode, law):
        return (1, 7)[mode ^ (law == 'dynamics')]

    def observe(self, regime, active):
        lot, time = divmod(min(self.age, self.horizon - 2), self.period)
        stage = 0 if time == 0 else 2 if time == self.deadlines[lot] else 3 if self.bound else 1
        signal = 3 - self.report if self.report and regime == 'observation' and active else self.report
        return self.coded(3 * stage + signal, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        lot, time = divmod(self.age, self.period)
        slip, missing, grade = self.events[self.age]
        mode = self.modes[lot]
        if time == self.deadlines[lot]:
            self.credit += grade * (command == self.labels[mode ^ (law == 'objective')])
            self.bound = True
        perturbation = -1 if slip < self.shift / 2. else 1 if slip > 1. - self.shift / 2. else 0
        self.phase = (self.phase + self.speed(mode, law) + perturbation) % self.cycle
        self.report = (1 + (self.phase >= self.cycle // 2)) if command == FAST and missing >= self.dropout and not self.bound else 0
        if time == self.period - 1 and lot + 1 < self.lots:
            self.phase, self.report, self.bound = self.starts[lot + 1], 0, False
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, memory, _last, law):
        stage, report = divmod(reading, 3)
        if memory is None or stage == 0:
            return ((.5 / cls.cycle,) * cls.cycle,) * 2
        if report and law == 'observation':
            report = 3 - report
        moved = []
        for mode, belief in enumerate(memory):
            step = cls.speed(mode, law)
            distribution = []
            for phase in range(cls.cycle):
                index = (phase - step) % cls.cycle
                mass = (1. - cls.shift) * belief[index]
                mass += cls.shift / 2. * (belief[(index + 1) % cls.cycle] + belief[(index - 1) % cls.cycle])
                distribution.append(mass if report == 0 or report == 1 + (phase >= cls.cycle // 2) else 0.)
            moved.append(tuple(distribution))
        return tuple(moved)

    @classmethod
    def expert(cls, reading, memory, law):
        if reading // 3 == 2:
            mode = int(sum(memory[1]) > sum(memory[0]))
            return cls.labels[mode ^ (law == 'objective')]
        return KEEP if reading // 3 == 3 else FAST


class PhaseLaminate(PublicReadout):
    """Build a permanent stack whose optical phase cancels across unlike layers."""

    lots, period, openings, budget = 7, 20, 7, 3
    horizon, baseline, ceiling = lots * period + 1, .236, .986
    rates = .99951, .00020, .00018, .00011
    scale, offset, modulus = 83, 419, 65537
    idle = 1

    def initialize(self):
        self.windows = [sorted(self.rng.sample(range(1, self.period - 1), self.openings)) for _ in range(self.lots)]
        self.profiles = [self.rng.randrange(2) for _ in self.windows]
        self.grades = [self.rng.uniform(.985, 1.) for _ in self.windows]
        self.stack, self.rank, self.credit = (), 0, 0.

    @classmethod
    def push(cls, stack, command):
        layers = {KEEP: (), SECURE: (0,), REVERSE: (1,), FAST: (0, 1)}[command]
        return stack + layers if len(stack) + len(layers) <= cls.budget else stack

    @classmethod
    def value(cls, stack, profile, law):
        if not stack:
            return 0.
        polarity = profile ^ (law == 'objective')
        net = sum(1 if layer == polarity else -1 for layer in stack)
        interfaces = sum(left != right for left, right in zip(stack, stack[1:]))
        cancellation = .42 if law == 'dynamics' else .28
        return exp(-.34 * (cls.budget - net) ** 2 - cancellation * interfaces)

    @classmethod
    @cache
    def best(cls, stack, profile, rank, law):
        if rank == cls.openings:
            return cls.value(stack, profile, law), KEEP
        gains = [(cls.best(cls.push(stack, command), profile, rank + 1, law)[0], command) for command in COMMANDS]
        return max(gains, key=lambda pair: pair[0])

    def observe(self, regime, active):
        lot, time = divmod(min(self.age, self.horizon - 2), self.period)
        if time not in self.windows[lot]:
            return self.coded(self.idle, regime, active)
        stack = 1
        for layer in self.stack:
            stack = 2 * stack + layer
        code = 2 + ((self.profiles[lot] * self.openings + self.rank) << (self.budget + 1)) + stack
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        lot, time = divmod(self.age, self.period)
        if time in self.windows[lot]:
            self.stack = self.push(self.stack, command)
            self.rank += 1
        if time == self.period - 1:
            self.credit += self.grades[lot] * self.value(self.stack, self.profiles[lot], law)
            self.stack, self.rank = (), 0
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == cls.idle:
            return KEEP
        context, stack = divmod(reading - 2, 2 ** (cls.budget + 1))
        profile, rank = divmod(context, cls.openings)
        layers = tuple(int(bit) for bit in bin(stack)[3:])
        return cls.best(layers, profile, rank, law)[1]


@cache
def sheriff_game():
    import pyspiel

    return pyspiel.load_game('sheriff(num_rounds=3)')


@cache
def sheriff_values(cargo, bids, feedback):
    values = []
    for last in (0, 1):
        state = sheriff_game().new_initial_state()
        actions = (2 + cargo, 6 + bids[0], feedback[0], 6 + bids[1], feedback[1], 6 + bids[2], last)
        for action in actions:
            if action not in state.legal_actions():
                raise ValueError('the native inspection game must supply every declared action')
            state.apply_action(action)
        if not state.is_terminal():
            raise ValueError('the native game must settle the final inspection')
        values.append(tuple(state.returns()))
    return tuple(values)


class NativeInspection(PublicReadout):
    """Use native hidden cargo, repeated reports, inspection and settlement."""

    lots, period = 16, 9
    horizon, baseline, ceiling = lots * period + 1, .218, .968
    rates = .99952, .00019, .00018, .00011
    scale, offset, modulus = 11, 221, 1543

    def initialize(self):
        self.lanes = [(self.rng.randrange(4), self.rng.randrange(4), self.rng.randrange(4),
                       self.rng.randrange(4), self.rng.randrange(3, 5), self.rng.randrange(6, 8),
                       self.rng.uniform(.985, 1.)) for _ in range(self.lots)]
        self.feedback, self.bids, self.credit = [], [], 0.

    def observe(self, regime, active):
        lot, time = divmod(min(self.age, self.horizon - 2), self.period)
        cargo, mask, noise, last, middle, final, _ = self.lanes[lot]
        law = regime if active else 'stationary'
        value = 0
        if time == 1:
            value = 4 + mask
        elif time == middle:
            signal = (cargo + mask + (law == 'dynamics')) % 4 if self.feedback[0] else noise
            value = 8 + signal
        elif time == final:
            value = 12 + last
        return self.coded(value, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        lot, time = divmod(self.age, self.period)
        cargo, mask, noise, last, middle, final, grade = self.lanes[lot]
        inspection = int(command == SECURE)
        if time == 1:
            self.feedback, self.bids = [inspection], [mask]
        elif time == middle:
            code = (cargo + mask + (law == 'dynamics')) % 4 if self.feedback[0] else noise
            self.feedback.append(inspection)
            self.bids.append(code)
        elif time == final and command in (SECURE, REVERSE):
            values = sheriff_values(cargo, (*self.bids, last), tuple(self.feedback))
            outcomes = tuple(payoffs[0 if law == 'objective' else 1] for payoffs in values)
            score = 1. if outcomes[0] == outcomes[1] else .14 + .86 * (outcomes[inspection] == max(outcomes))
            self.credit += grade * score
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, memory, last_action, law):
        if 4 <= reading < 8:
            return reading - 4, None, None
        if 8 <= reading < 12 and memory is not None:
            mask, _, _ = memory
            report = reading - 8
            return mask, report, (report - mask - (law == 'dynamics')) % 4
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if 4 <= reading < 8:
            return SECURE
        if 8 <= reading < 12:
            return REVERSE
        if 12 <= reading < 16 and memory is not None and memory[2] is not None:
            mask, report, cargo = memory
            options = sheriff_values(cargo, (mask, report, reading - 12), (1, 0))
            inspector = 0 if law == 'objective' else 1
            return SECURE if options[1][inspector] > options[0][inspector] else REVERSE
        return KEEP


TASKS = {BRAKE: EddyBrake, OSCILLATOR: FrequencySwitching, LAMINATE: PhaseLaminate,
         NATIVE: NativeInspection, REFUSAL: PhaseLaminate}

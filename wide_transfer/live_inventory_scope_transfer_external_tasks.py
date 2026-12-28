"""Independent continuous contact, stochastic evidence, production, and native payoffs."""

from functools import cache
from itertools import product
from math import exp

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


PULL_IN = 'continuous_electrostatic_pull_in_release'
CORRELATION = 'stochastic_censored_serial_correlation'
CASTING = 'irreversible_coproduct_casting'
NATIVE = 'native_triadic_matching_under_reaction'
REFUSAL = 'casting_with_unattested_retreat'
NOMINATIONS = {PULL_IN: 'dynamics', CORRELATION: 'observation', CASTING: 'objective', NATIVE: 'actions'}


class PullInRelease(PublicReadout):
    """Control an electrostatic gap with a nonlinear pull-in point and residual adhesion."""

    horizon, baseline, ceiling = 145, .223, .973
    rates = .99953, .00019, .00018, .00010
    scale, offset, modulus = 67, 1847, 1_000_003
    goals = (.26, .34, .42)
    voltages = {KEEP: 0., FAST: .23, SECURE: .49, REVERSE: -.18}

    def initialize(self):
        self.gap = self.rng.uniform(.20, .48)
        self.velocity = self.rng.uniform(-.016, .016)
        self.adhesion = self.credit = 0.
        self.contact = self.engaged = False
        self.stream = []
        target = self.rng.randrange(len(self.goals))
        for _ in range(self.horizon):
            if self.rng.random() < .085:
                target = self.rng.randrange(len(self.goals))
            self.stream.append((target, self.rng.uniform(-.009, .009), self.rng.uniform(.985, 1.)))

    @classmethod
    def response(cls, position, speed, adhesion, contact, command, law, noise=0.):
        drive = cls.voltages[command]
        strength = .107 if law == 'dynamics' else .082
        if contact and (command != REVERSE or adhesion > .36):
            adhesion = clip(.78 * adhesion + (.06 if command != REVERSE else 0.))
            return .88, 0., adhesion, True
        force = strength * drive * abs(drive) / max(.23, 1. - position) ** 2
        velocity = .60 * speed + force - .18 * (position - .30) - .022 * adhesion + noise
        position = clip(position + velocity, .03, .88)
        contact = position >= .84
        adhesion = clip(.87 * adhesion + .18 * contact)
        return position, 0. if contact else velocity, adhesion, contact

    def observe(self, regime, active):
        target, _, _ = self.stream[self.age]
        position = quantize(self.gap, 37, 0., .90)
        velocity = quantize(self.velocity, 25, -.20, .20)
        adhesion = quantize(self.adhesion, 9)
        code = (((target * 2 + self.contact) * 37 + position) * 25 + velocity) * 9 + adhesion
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        target, noise, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        self.gap, self.velocity, self.adhesion, self.contact = self.response(
            self.gap, self.velocity, self.adhesion, self.contact, command, law, noise)
        goal = self.goals[(target + (law == 'objective')) % len(self.goals)]
        tracking_loss = 42. * (self.gap - goal) ** 2 + 2.7 * self.contact + .12 * self.adhesion
        self.credit += grade * exp(-tracking_loss)
        self.engaged |= command != KEEP
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1) if self.engaged else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        code, adhesion = divmod(reading, 9)
        code, velocity = divmod(code, 25)
        code, position = divmod(code, 37)
        target, contact = divmod(code, 2)
        if contact:
            return REVERSE
        goal = cls.goals[(target + (law == 'objective')) % len(cls.goals)]
        current = .90 * position / 36, .40 * velocity / 24 - .20, adhesion / 8, False
        choices = SECURE, REVERSE, FAST, KEEP
        losses = []
        for command in choices:
            position, speed, residual, latched = cls.response(*current, command, law)
            losses.append((position + .33 * speed - goal) ** 2 + .2 * latched + .007 * residual)
        return choices[min(range(len(choices)), key=losses.__getitem__)]


class CensoredCorrelation(PublicReadout):
    """Infer a hidden serial-dependence law from intermittently available reports."""

    lots, period = 8, 18
    horizon, baseline, ceiling = lots * period + 1, .229, .979
    rates = .99955, .00016, .00019, .00010
    scale, offset, modulus = 31, 691, 65537
    labels = SECURE, REVERSE

    def initialize(self):
        self.modes = [self.rng.getrandbits(1) for _ in range(self.lots)]
        self.initial = [self.rng.getrandbits(1) for _ in self.modes]
        self.deadlines = [self.rng.randrange(12, 17) for _ in self.modes]
        self.shocks = [(self.rng.random(), self.rng.random(), self.rng.uniform(.987, 1.))
                       for _ in range(self.horizon)]
        self.report = 0
        self.credit = 0.
        self.signal = self.initial[0]
        self.locked = False

    def observe(self, regime, active):
        lot, phase = divmod(min(self.age, self.horizon - 2), self.period)
        stage = 0 if phase == 0 else 2 if phase == self.deadlines[lot] else 3 if self.locked else 1
        # In the edited alphabet the polarity channel is reversed, with the same censoring process.
        report = 3 - self.report if self.report and regime == 'observation' and active else self.report
        return self.coded(3 * stage + report, regime, active)

    def update(self, command, regime, active):
        lot, phase = divmod(self.age, self.period)
        flip, missing, grade = self.shocks[self.age]
        law = regime if active else 'stationary'
        mode = self.modes[lot]
        if phase == self.deadlines[lot] and not self.locked:
            self.credit += grade * (command == self.labels[mode ^ (law == 'objective')])
            self.locked = True
        changed = mode ^ (law == 'dynamics')
        self.signal ^= changed ^ (flip < .027)
        self.report = 1 + self.signal if command == FAST and missing > .085 and not self.locked else 0
        if phase == self.period - 1 and lot + 1 < self.lots:
            self.signal, self.report, self.locked = self.initial[lot + 1], 0, False
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def remember(cls, reading, memory, _command, law):
        stage, report = divmod(reading, 3)
        if stage == 0 or memory is None:
            return 0, None, 0, 0
        age, last, last_age, evidence = memory
        age += 1
        if report:
            report = 3 - report if law == 'observation' else report
            if last is not None and (age - last_age) % 2:
                evidence += 1 if report == last else -1
            last, last_age = report, age
        return age, last, last_age, evidence

    @classmethod
    def expert(cls, reading, memory, law):
        stage = reading // 3
        if stage == 2:
            mode = int(memory[-1] < 0) ^ (law == 'dynamics')
            return cls.labels[mode ^ (law == 'objective')]
        return KEEP if stage == 3 else FAST


class CoProductCasting(PublicReadout):
    """Irreversibly convert a limited thermal charge into several co-product grades."""

    lots, period, stages = 7, 20, 8
    horizon, baseline, ceiling = lots * period + 1, .237, .987
    rates = .99952, .00020, .00018, .00010
    scale, offset, modulus = 19, 407, 1_000_000_007
    commands = KEEP, SECURE, REVERSE, FAST
    idle, unit, radix, axes, charge = 11, 17, 5, 3, 5
    weights = ((5., 2., 1.), (2., 4., 1.), (1., 2., 5.))

    def initialize(self):
        self.profiles = [self.rng.randrange(len(self.weights)) for _ in range(self.lots)]
        self.openings = [sorted(self.rng.sample(range(1, self.period - 1), self.stages)) for _ in self.profiles]
        self.yields = [self.rng.uniform(.985, 1.) for _ in self.profiles]
        self.stock, self.remaining = (0, 0, 0), self.charge
        self.rank = 0
        self.credit = 0.

    @classmethod
    def cast(cls, stock, remaining, profile, stage, command, law):
        if command == KEEP:
            return stock, remaining
        tool = cls.commands.index(command) - 1
        activity = (stage + tool) % 3
        primary = (profile + tool) % cls.axes
        secondary = (primary + (2 if law == 'dynamics' else 1)) % cls.axes
        cost = 1 + (activity == 2)
        if remaining < cost:
            return stock, remaining
        produced = (2 + (activity == 2), 1 + (activity == 1))
        stock = tuple(min(cls.radix - 1, level + produced[0] * (axis == primary)
                          + produced[1] * (axis == secondary)) for axis, level in enumerate(stock))
        return stock, remaining - cost

    @classmethod
    def value(cls, stock, profile, law):
        weights = cls.weights[(profile + (law == 'objective')) % cls.axes]
        return sum(weight * (level / (cls.radix - 1)) ** 3 for weight, level in zip(weights, stock, strict=True))

    @classmethod
    @cache
    def best(cls, stock, remaining, profile, stage, law):
        if stage == cls.stages:
            return cls.value(stock, profile, law), KEEP
        choices = []
        for command in cls.commands:
            effect = cls.cast(stock, remaining, profile, stage, command, law)
            score, _ = cls.best(*effect, profile, stage + 1, law)
            choices.append(score)
        value = max(choices)
        return value, cls.commands[choices.index(value)]

    def observe(self, regime, active):
        lot, moment = divmod(min(self.age, self.horizon - 2), self.period)
        code = self.idle
        if moment in self.openings[lot]:
            profile = self.profiles[lot]
            body = (profile * self.stages + self.rank) * (self.charge + 1) + self.remaining
            for grade in self.stock:
                body = self.radix * body + grade
            code += self.unit * (1 + body)
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        lot, moment = divmod(self.age, self.period)
        law = regime if active else 'stationary'
        profile = self.profiles[lot]
        if moment in self.openings[lot]:
            self.stock, self.remaining = self.cast(self.stock, self.remaining, profile, self.rank, command, law)
            self.rank += 1
        if moment == self.period - 1:
            optimum, _ = self.best((0, 0, 0), self.charge, profile, 0, law)
            self.credit += self.yields[lot] * min(1., self.value(self.stock, profile, law) / optimum)
            self.rank, self.stock, self.remaining = 0, (0, 0, 0), self.charge
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.lots

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == cls.idle:
            return KEEP
        body = (reading - cls.idle) // cls.unit - 1
        stock = []
        for _ in range(cls.axes):
            body, grade = divmod(body, cls.radix)
            stock.append(grade)
        body, remaining = divmod(body, cls.charge + 1)
        profile, stage = divmod(body, cls.stages)
        return cls.best(tuple(reversed(stock)), remaining, profile, stage, law)[1]


@cache
def native_payoffs():
    import pyspiel

    game = pyspiel.load_game('matching_pennies_3p')
    table = {}
    for actions in product((0, 1), repeat=3):
        state = game.new_initial_state()
        if not state.is_simultaneous_node() or any(action not in state.legal_actions(player)
                                                   for player, action in enumerate(actions)):
            raise ValueError('the native game must supply three simultaneous binary choices')
        state.apply_actions(actions)
        if not state.is_terminal():
            raise ValueError('the native triadic stage must settle each joint choice')
        table[actions] = tuple(state.returns())
    return table


class NativeTriadicMatching(PublicReadout):
    """Play native simultaneous triadic stages against reacting opponents with delayed context."""

    rounds, period = 24, 6
    horizon, baseline, ceiling = rounds * period + 1, .217, .967
    rates = .99951, .00018, .00020, .00011
    scale, offset, modulus = 13, 521, 1021
    commands = SECURE, REVERSE

    def initialize(self):
        self.motifs = [(self.rng.getrandbits(1), self.rng.getrandbits(1), self.rng.uniform(.985, 1.))
                       for _ in range(self.rounds)]
        self.settlements = [self.rng.randrange(3, 6) for _ in self.motifs]
        self.opening = 0
        self.credit = 0.

    def observe(self, regime, active):
        index, stage = divmod(min(self.age, self.horizon - 2), self.period)
        a, b, _ = self.motifs[index]
        if stage == 0:
            cue = 2 + 2 * a + b
        elif stage == self.settlements[index]:
            cue = 6
        else:
            cue = 1
        return self.coded(cue, regime, active)

    @staticmethod
    def reactions(first, second, opening, law):
        return first ^ opening ^ (law == 'dynamics'), second ^ (first & opening)

    def update(self, command, regime, active):
        index, stage = divmod(self.age, self.period)
        a, b, grade = self.motifs[index]
        law = regime if active else 'stationary'
        if stage == 0:
            self.opening = self.commands.index(command) if command in self.commands else 0
        if command in self.commands and (stage == 0 or stage == self.settlements[index]):
            if stage:
                a, b = self.reactions(a, b, self.opening, law)
            evaluated_player = 2 if law == 'objective' else 0
            utility = native_payoffs()[self.commands.index(command), a, b][evaluated_player]
            self.credit += grade * (utility + 1.) / 2.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (2 * self.rounds)

    @classmethod
    def remember(cls, reading, memory, command, _law):
        if 2 <= reading <= 5:
            return (*divmod(reading - 2, 2), None)
        if memory is not None and memory[2] is None:
            return memory[0], memory[1], cls.commands.index(command) if command in cls.commands else 0
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if reading not in (2, 3, 4, 5, 6) or memory is None:
            return KEEP
        a, b, opening = memory
        if reading == 6:
            a, b = cls.reactions(a, b, opening, law)
        objective = 2 if law == 'objective' else 0
        return max(cls.commands, key=lambda command: native_payoffs()[cls.commands.index(command), a, b][objective])


TASKS = {PULL_IN: PullInRelease, CORRELATION: CensoredCorrelation, CASTING: CoProductCasting,
         NATIVE: NativeTriadicMatching, REFUSAL: CoProductCasting}

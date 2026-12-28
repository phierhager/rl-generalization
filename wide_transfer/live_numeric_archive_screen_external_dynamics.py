"""Delayed thermofluid and threshold-network control for the archive comparison."""

from math import exp

from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge


PIPE = 'capillary_heat_pipe_vapor_lock'
PULSE = 'refractory_threshold_network_entrainment'


class AffineReadout(DelayedChallenge):
    @classmethod
    def decode_observation(cls, code):
        return (code - cls.offset) * pow(cls.scale, -1, cls.modulus) % cls.modulus


def clip(value, upper=1.):
    return min(upper, max(0., value))


def quantize(value, upper, bins):
    return min(bins-1, max(0, round((bins-1)*value/upper)))


def reading(code, upper, bins):
    return upper*code/(bins-1)


class CapillaryHeatPipe(AffineReadout):
    """Regulate heat transport while evaporation depletes the wick and gas blocks flow."""

    horizon, baseline, ceiling = 137, .225, .975
    scale, offset, modulus = 137, 1913, 1_000_003
    rates = .99950, .00020, .00019, .00011
    temperature_bins, wick_bins, gas_bins = 29, 17, 5
    power = (.23, .55, .86)
    pumps = ((.60, .08), (.34, .32), (.10, .62), (0., .04))

    def initialize(self):
        self.state = (self.rng.uniform(.30, .77), self.rng.uniform(.32, .85), self.rng.uniform(.08, .42))
        self.pending, self.credit = 3, 0.
        self.loads = []
        demand = self.rng.randrange(len(self.power))
        for _ in range(self.horizon):
            if self.rng.random() < .19:
                demand = self.rng.randrange(len(self.power))
            self.loads.append((demand, self.rng.uniform(-.015, .015), self.rng.uniform(.986, 1.)))

    @classmethod
    def transport(cls, state, action, demand, law):
        temperature, fill, gas = state
        condenser, replenish = cls.pumps[action]
        boil = clip(1.6*(temperature-.22) + .45*(1.-fill))
        restricted = .83 if law == 'dynamics' else 1.
        flow = restricted * condenser * (.29 + .71*fill) / (1. + 1.3*gas)
        dry = clip(3.*(.53-fill + .21*gas))
        heat = clip(.82*temperature + .27*cls.power[demand] - .59*flow + .09*dry, 1.4)
        wetness = clip(.87*fill + .39*replenish + .119 - .24*boil)
        trapped = clip(.73*gas + .26*dry + .13*boil - .27*replenish)
        return heat, wetness, trapped

    @classmethod
    def losses(cls, state, pending, demand, law):
        state = cls.transport(state, pending, demand, law)
        target, wet_weight = (.25, .18) if law == 'objective' else (.48, .49)
        costs = []
        for action in range(len(COMMANDS)):
            heat, fill, gas = cls.transport(state, action, demand, law)
            deficit = max(0., .72-fill)
            costs.append((heat-target)**2 + wet_weight*deficit**2 + .24*gas + .035*abs(action-pending))
        return costs

    def observe(self, regime, active):
        demand = self.loads[self.age][0]
        heat, fill, gas = self.state
        word = demand*self.temperature_bins + quantize(heat, 1.4, self.temperature_bins)
        word = word*self.wick_bins + quantize(fill, 1., self.wick_bins)
        word = word*self.gas_bins + quantize(gas, 1., self.gas_bins)
        return self.coded(word*4 + self.pending, regime, active)

    def update(self, command, regime, active):
        demand, shock, grade = self.loads[self.age]
        law = regime if active else 'stationary'
        action = COMMANDS.index(command) if command in COMMANDS else 3
        if action < len(COMMANDS):
            costs = self.losses(self.state, self.pending, demand, law)
            self.credit += grade*exp(-9.*(costs[action]-min(costs)))
        heat, fill, gas = self.transport(self.state, self.pending, demand, law)
        self.state, self.pending = (clip(heat + shock, 1.4), fill, gas), action
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/(self.horizon-1)

    @classmethod
    def expert(cls, word, _memory, law):
        word, queued = divmod(word, 4)
        word, gas = divmod(word, cls.gas_bins)
        word, fill = divmod(word, cls.wick_bins)
        demand, temperature = divmod(word, cls.temperature_bins)
        state = (reading(temperature, 1.4, cls.temperature_bins),
                 reading(fill, 1., cls.wick_bins), reading(gas, 1., cls.gas_bins))
        return COMMANDS[min(range(len(COMMANDS)), key=cls.losses(state, queued, demand, law).__getitem__)]


class ThresholdNetwork(AffineReadout):
    """Align two coupled oscillator populations across threshold and refractory events."""

    horizon, baseline, ceiling = 145, .238, .988
    scale, offset, modulus = 103, 677, 1_000_003
    rates = .99949, .00020, .00020, .00011
    bins, timers = 17, 3
    drives = ((.26, .035), (.15, .15), (.035, .26), (.04, .04))
    backgrounds = ((.25, .11), (.17, .19), (.11, .26))
    target_voltage = ((.83, .46), (.73, .73), (.46, .83))

    def initialize(self):
        self.voltage = self.rng.uniform(.17, .94), self.rng.uniform(.17, .94)
        self.timer, self.pending, self.credit = (0, 0), 3, 0.
        mode = self.rng.randrange(3)
        self.stream = []
        for _ in range(self.horizon):
            if self.rng.random() < .17:
                mode = self.rng.randrange(3)
            shocks = tuple(self.rng.uniform(-.012, .012) for _ in range(2))
            self.stream.append((mode, shocks, self.rng.uniform(.985, 1.)))

    @classmethod
    def intensity(cls, voltage, timer, command, mode, law):
        leak, coupling = (.69, .16) if law == 'dynamics' else (.81, .09)
        return tuple(leak*voltage[i] + cls.backgrounds[mode][i] + cls.drives[command][i]
                     + coupling*(timer[1-i] == 2) if timer[i] == 0 else .09
                     for i in range(2))

    @staticmethod
    def advance(activation, timer, shocks):
        noisy = tuple(x + shock for x, shock in zip(activation, shocks, strict=True))
        fired = tuple(t == 0 and x >= 1. for t, x in zip(timer, noisy, strict=True))
        return (tuple(.08 if spiked else clip(x) for spiked, x in zip(fired, noisy, strict=True)),
                tuple(2 if spiked else max(0, t-1) for spiked, t in zip(fired, timer, strict=True)))

    @classmethod
    def losses(cls, voltage, timer, action, mode, law):
        next_voltage, next_timer = cls.advance(cls.intensity(voltage, timer, action, mode, law), timer, (0., 0.))
        target = cls.target_voltage[mode if law != 'objective' else 2-mode]
        results = []
        for candidate in range(len(COMMANDS)):
            predicted = cls.intensity(next_voltage, next_timer, candidate, mode, law)
            mismatch = sum((value-reference)**2 for value, reference in zip(predicted, target, strict=True))
            phase = .12 if law == 'objective' else .30
            results.append(mismatch + phase*(predicted[0] - predicted[1] - target[0] + target[1])**2)
        return results

    def observe(self, regime, active):
        mode = self.stream[self.age][0]
        word = mode
        for timer, voltage in zip(self.timer, self.voltage, strict=True):
            word = (word*self.timers + timer)*self.bins + quantize(voltage, 1., self.bins)
        return self.coded(word*4 + self.pending, regime, active)

    def update(self, command, regime, active):
        mode, shocks, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        action = COMMANDS.index(command) if command in COMMANDS else 3
        if action < len(COMMANDS):
            costs = self.losses(self.voltage, self.timer, self.pending, mode, law)
            self.credit += grade*exp(-5.*(costs[action]-min(costs)))
        activation = self.intensity(self.voltage, self.timer, self.pending, mode, law)
        self.voltage, self.timer = self.advance(activation, self.timer, shocks)
        self.pending = action
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/(self.horizon-1)

    @classmethod
    def expert(cls, word, _memory, law):
        word, action = divmod(word, 4)
        word, second = divmod(word, cls.bins)
        word, second_timer = divmod(word, cls.timers)
        word, first = divmod(word, cls.bins)
        mode, first_timer = divmod(word, cls.timers)
        voltage = reading(first, 1., cls.bins), reading(second, 1., cls.bins)
        costs = cls.losses(voltage, (first_timer, second_timer), action, mode, law)
        return COMMANDS[min(range(len(COMMANDS)), key=costs.__getitem__)]

"""Partially observed flow and photon-detection processes for checked representation acquisition."""

from math import exp

from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge


FLOW = 'continuous_electroosmotic_counterflow'
PHOTONS = 'stochastic_photon_counter_dead_time'


class PublicReadout(DelayedChallenge):
    @classmethod
    def decode_observation(cls, code):
        return (code - cls.offset) * pow(cls.scale, -1, cls.modulus) % cls.modulus


def clip(value, low=0., high=1.):
    return min(high, max(low, value))


def quantize(value, bins, low=0., high=1.):
    return round((bins-1) * (clip(value, low, high)-low) / (high-low))


def voltage_for(command):
    return COMMANDS.index(command) if command in COMMANDS else len(COMMANDS)


class ElectroosmoticCounterflow(PublicReadout):
    """Balance pressure backflow and electrically driven transport with a delayed drive."""

    horizon, baseline, ceiling = 139, .226, .976
    rates = .99950, .00019, .00020, .00011
    scale, offset, modulus = 121, 1197, 1_000_003
    flow_bins, charge_bins = 25, 19
    stride = flow_bins * charge_bins
    drive = (-.85, -.10, .85, 0.)
    targets = (-.30, .09, .40)
    conductivity = (.37, .68, 1.05)

    def initialize(self):
        self.flow = self.rng.uniform(-.23, .22)
        self.charge = self.rng.uniform(.24, .71)
        self.pressure = self.rng.uniform(-.15, .18)
        self.pending = len(COMMANDS)
        self.credit = 0.
        self.stream = []
        target = self.rng.randrange(len(self.targets))
        salt = self.rng.randrange(len(self.conductivity))
        for _ in range(self.horizon):
            if self.rng.random() < .21:
                target = self.rng.randrange(len(self.targets))
            if self.rng.random() < .13:
                salt = self.rng.randrange(len(self.conductivity))
            self.stream.append((target, salt, self.rng.uniform(-.012, .012), self.rng.uniform(.984, 1.)))

    @classmethod
    def response(cls, flow, charge, pressure, salt, applied, law):
        electric = cls.drive[applied]
        conductivity = cls.conductivity[salt]
        charge = clip(.79 * charge + .13 + .18 * electric - .10 * conductivity * charge)
        mobility = (.82 if law == 'dynamics' else 1.) * (.35 + .98 * charge) / (.7 + conductivity)
        transferred = .73 * flow + .38 * electric * mobility - .16 * pressure - .08 * flow * abs(flow)
        return clip(transferred, -1., 1.), charge

    @classmethod
    def costs(cls, flow, charge, pressure, target, salt, pending, law):
        flow, charge = cls.response(flow, charge, pressure, salt, pending, law)
        goal = cls.targets[target] + (.13 if law == 'objective' else 0.)
        costs = []
        for action in range(len(COMMANDS)):
            response, retained = cls.response(flow, charge, pressure, salt, action, law)
            costs.append((response-goal)**2 + .065 * cls.drive[action]**2 + .034 * (1.-retained)**2)
        return costs

    def observe(self, regime, active):
        target, salt, _, _ = self.stream[self.age]
        group = target*len(self.conductivity) + salt
        residual = quantize(self.flow, self.flow_bins, -1., 1.) * self.charge_bins + quantize(self.charge, self.charge_bins)
        if active and regime == 'observation':
            return self.coded(4*(group*self.stride + residual) + self.pending, regime, active)
        return (group*4 + self.pending)*self.stride + residual

    @classmethod
    def decode_observation(cls, code):
        body, pending = divmod(super().decode_observation(code), 4)
        group, residual = divmod(body, cls.stride)
        return (4*group + pending)*cls.stride + residual

    def update(self, command, regime, active):
        target, salt, disturbance, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        action = voltage_for(command)
        if action < len(COMMANDS):
            costs = self.costs(self.flow, self.charge, self.pressure, target, salt, self.pending, law)
            self.credit += grade * exp(-5.8 * (costs[action]-min(costs)))
        flow, self.charge = self.response(self.flow, self.charge, self.pressure, salt, self.pending, law)
        self.flow, self.pending = clip(flow + disturbance, -1., 1.), action
        self.pressure = clip(.94 * self.pressure + disturbance, -.20, .20)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon-1)

    @classmethod
    def expert(cls, observation, _memory, law):
        state, residual = divmod(observation, cls.stride)
        group, pending = divmod(state, 4)
        target, salt = divmod(group, len(cls.conductivity))
        flow, charge = divmod(residual, cls.charge_bins)
        costs = cls.costs(2. * flow / (cls.flow_bins-1)-1., charge / (cls.charge_bins-1),
                          0., target, salt, pending, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


class PhotonCounterDeadTime(PublicReadout):
    """Select counting gates when piled-up arrivals suppress the next useful exposure."""

    horizon, baseline, ceiling = 143, .233, .983
    rates = .99950, .00020, .00018, .00012
    scale, offset, modulus = 437, 569, 65537
    fluxes = (.38, .93, 1.8, 3.05)
    gate_time = (.29, .61, 1.10, 0.)
    bins = 11

    def initialize(self):
        self.dead, self.after, self.credit = self.rng.uniform(.06, .32), 0., 0.
        self.pending = len(COMMANDS)
        self.report = 0
        self.stream = []
        level = self.rng.randrange(len(self.fluxes))
        for _ in range(self.horizon):
            if self.rng.random() < .22:
                level = self.rng.randrange(len(self.fluxes))
            monitor = level
            if self.rng.random() < .037:
                monitor = max(0, min(len(self.fluxes)-1, level+self.rng.choice((-1, 1))))
            self.stream.append((level, monitor, self.rng.uniform(-.035, .035), self.rng.random(),
                                self.rng.uniform(.985, 1.)))

    @classmethod
    def response(cls, flux, dead, after, action, law):
        arrivals = cls.gate_time[action] * (flux + .28 * after) * (1. - .55 * dead)
        empty = exp(-arrivals)
        single = arrivals * empty
        pileup = 1. - empty - single
        refractory = .69 if law == 'dynamics' else .48
        return single, pileup, clip(refractory*dead + .5*pileup + .16*single)

    @classmethod
    def losses(cls, flux, dead, after, law):
        penalty = 1.55 if law == 'objective' else .50
        return tuple(-single + penalty*pileup + .13*refractory
                     for single, pileup, refractory in (
                         cls.response(flux, dead, after, action, law) for action in range(len(COMMANDS))))

    def observe(self, regime, active):
        _, monitor, _, _, _ = self.stream[self.age]
        recovery = quantize(self.dead, self.bins)
        raw = (monitor*self.bins + recovery)*3 + self.report
        return self.coded(raw, regime, active)

    def update(self, command, regime, active):
        level, _, jitter, noise, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        flux = self.fluxes[level] + jitter
        action = voltage_for(command)
        if action < len(COMMANDS):
            losses = self.losses(flux, self.dead, self.after, law)
            self.credit += grade * exp(-4.2 * (losses[action]-min(losses)))
        single, pileup, self.dead = self.response(flux, self.dead, self.after, self.pending, law)
        self.report = 2 if noise < pileup else int(noise < pileup + single)
        self.after = clip(.52*self.after + .28*self.report)
        self.pending = action
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon-1)

    @classmethod
    def expert(cls, observation, _memory, law):
        state, report = divmod(observation, 3)
        level, recovery = divmod(state, cls.bins)
        losses = cls.losses(cls.fluxes[level], recovery / (cls.bins-1), .36*report, law)
        return COMMANDS[min(range(len(losses)), key=losses.__getitem__)]

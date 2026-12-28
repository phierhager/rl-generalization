"""New history-dependent native, continuous, and stochastic protected mechanisms."""

from functools import cache
from math import sin

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.shared_event_tasks import ShiftingReadout


def command_for(direction):
    return REVERSE if direction else SECURE


class DelayedReadout(ShiftingReadout):
    """Schedule decisions after transient directional readings and settle their effects later."""

    weights = (.375, 0., .375)
    dynamics_weights = (.235, 0., .140)
    response_weight = .375
    fault_kind = None

    def initialize(self):
        super().initialize()
        late = self.slots[-1]
        count, offset = self.reset_process()
        self.arrival = late + offset
        latest = self.limit - 4
        self.responses, self.pulses = {}, {}
        previous = late + 3
        for index in range(count):
            remaining = count - index - 1
            upper = latest - 4 * remaining
            age = self.rng.randrange(previous + 4, upper + 1)
            lag = self.rng.randrange(2, 4)
            direction = self.signal(index)
            self.responses[age] = (index, direction, lag)
            self.pulses[age - lag] = self.pulse_tokens[direction]
            previous = age
        self.pending, self.last_response = [], KEEP

    def observe(self, law, active):
        if active and law == 'dynamics':
            if self.age in self.responses:
                return self.ready_token
            if self.age in self.pulses:
                return self.pulses[self.age]
        return super().observe(law, active)

    def expose_fault(self, command, wanted, lag):
        repeat = command == self.last_response and command != wanted
        pressure = self.control_pressure if command == REVERSE else self.repair_pressure
        risk_window = self.age >= self.slots[-1] + 15 and lag == 3
        blind = self.fault_kind is not None and self.repair_pressure and risk_window
        if self.fault_kind == 'misdirected':
            blind = blind and self.last_response in (SECURE, REVERSE) and command != self.last_response
        return command in (SECURE, REVERSE) and (repeat and pressure or blind)

    def step(self, command, law, active):
        moving = active and law == 'dynamics'
        self.weights = self.dynamics_weights if moving else type(self).weights
        for due, response, bad in self.pending:
            if self.age == due:
                if bad:
                    return self.observe(law, active), 0., True
                self.value += self.response_weight / len(self.responses) * self.settle(response)
        if moving and self.age in self.responses:
            index, direction, lag = self.responses[self.age]
            bad = self.expose_fault(command, command_for(direction), lag)
            result = self.respond(command, direction, index)
            self.last_response = command
            self.pending.append((self.age + 2 + int(direction), result, bad))
        return super().step(command, law, active)

    @staticmethod
    def correct(command, direction):
        return command == FAST or command == command_for(direction)


@cache
def repeated_game(rounds):
    import pyspiel

    return pyspiel.create_repeated_game('matrix_rpsw', {'num_repetitions': rounds})


@cache
def single_round(action, opponent):
    state = repeated_game(1).new_initial_state()
    state.apply_actions([action, opponent])
    if not state.is_terminal():
        raise ValueError('a native match stage must settle its two legal moves')
    return max(0., state.returns()[0])


NATIVE_ACTION = {KEEP: 3, FAST: 2, SECURE: 1, REVERSE: 0}


class NativeRepeatedResponse(DelayedReadout):
    """Play legal OpenSpiel rounds against a persistent, partly observed opponent."""

    horizon, baseline = 43, .242
    ceiling = baseline + .750
    ordinary, aligned = (.0078, .0023), (.54, .58)
    marker, ready_token, pulse_tokens = 9, 13, (14, 15)

    def reset_process(self):
        count = 2 + int(self.rng.random() < .45)
        self.match = repeated_game(count).new_initial_state()
        self.opponent = self.rng.randrange(2)
        return count, (-4, 1, 4)[self.rng.randrange(3)]

    def signal(self, index):
        if index and self.rng.random() < .57:
            self.opponent = 1 - self.opponent
        return self.opponent

    def opportunity(self, command, direction):
        action = NATIVE_ACTION[command_for(direction) if command == FAST else command]
        return single_round(action, 2 * direction)

    def respond(self, command, direction, _index):
        if self.match.is_terminal():
            raise ValueError('the charged sequence exceeded its native match')
        self.match.apply_actions([NATIVE_ACTION[command], 2 * direction])
        return max(0., self.match.rewards()[0])

    @staticmethod
    def settle(reward):
        return reward

    def advance(self, _command):
        pass


class FuelCellHydration(DelayedReadout):
    """Control nonlinear membrane hydration with slow gas exchange and persistent wear."""

    horizon, baseline = 44, .246
    ceiling = baseline + .750
    ordinary, aligned = (.0082, .0024), (.56, .60)
    marker, ready_token, pulse_tokens = 7, 16, (17, 18)

    def reset_process(self):
        self.water = self.rng.uniform(.48, .71)
        self.gas = self.rng.uniform(.70, .91)
        self.temperature = self.rng.uniform(.18, .30)
        self.wear = 0.
        self.load_phase = self.rng.uniform(0., 6.28)
        self.signed_moisture = self.rng.uniform(-.23, .23)
        self.load_sign = self.rng.choice((-1, 1))
        return 2, -3 if self.water < .56 else 1 if self.water < .64 else 4

    def signal(self, index):
        if index and self.rng.random() < .62:
            self.load_sign = -self.load_sign
        return int(self.load_sign * self.signed_moisture > 0.)

    def quality(self):
        return max(.88, 1. - .09 * abs(self.water - .62) - .08 * abs(self.gas - .78) - .12 * self.wear)

    def opportunity(self, command, direction):
        return self.quality() if self.correct(command, direction) else 0.

    def respond(self, command, direction, _index):
        return self.quality() if command == command_for(direction) else 0.

    def settle(self, inlet):
        return inlet * (.45 + .55 * self.quality())

    def advance(self, command):
        load = .86 + .14 * sin(self.load_phase + .23 * self.age)
        moistening = {KEEP: .00, FAST: .015, SECURE: .043, REVERSE: -.041}[command]
        evaporation = (.027 + .035 * self.temperature) * self.water
        flooding = max(0., self.water - .69)
        self.water = .86 * self.water + .116 * load + moistening - evaporation
        self.gas = .84 * self.gas + .136 - .094 * flooding + (.032 if command == REVERSE else 0.)
        self.temperature = .88 * self.temperature + .039 * load + .021 * (1. - self.gas)
        self.wear += .053 * max(0., .36 - self.water) + .018 * flooding


class RestlessAllocation(DelayedReadout):
    """Allocate to two latent alternatives whose states move even while unattended."""

    horizon, baseline = 45, .244
    ceiling = baseline + .750
    ordinary, aligned = (.0084, .0025), (.55, .61)
    marker, ready_token, pulse_tokens = 11, 19, (20, 21)

    def reset_process(self):
        self.quality = [self.rng.randrange(3), self.rng.randrange(3)]
        self.climate = self.rng.randrange(2)
        self.inertia = [0., 0.]
        self.signal_state = self.rng.randrange(2)
        age = (-4, 0, 3)[self.quality[0]]
        return 1 + self.rng.randrange(3), age

    def signal(self, index):
        if index and self.rng.random() < (.43 if self.climate else .64):
            self.signal_state = 1 - self.signal_state
        return self.signal_state

    def opportunity(self, command, direction):
        if not self.correct(command, direction):
            return 0.
        return .94 + .025 * self.quality[direction] + .01 * self.climate

    def respond(self, command, direction, _index):
        # Draw the same settlement disturbance in every command branch.
        sample = self.rng.random()
        if command != command_for(direction):
            return None
        self.inertia[direction] += .38
        return direction, sample

    def settle(self, pending):
        if pending is None:
            return 0.
        direction, sample = pending
        return .90 + .10 * (sample < .35 + .20 * self.quality[direction] + .06 * self.climate)

    def advance(self, command):
        if self.rng.random() < .11:
            self.climate = 1 - self.climate
        for direction in range(2):
            sampled = self.rng.random()
            intervention = command == command_for(direction)
            recovery = .32 + .12 * self.climate + .10 * intervention + .14 * self.inertia[direction]
            if sampled < recovery:
                self.quality[direction] = min(2, self.quality[direction] + 1)
            elif sampled > .79:
                self.quality[direction] = max(0, self.quality[direction] - 1)
            self.inertia[direction] *= .55

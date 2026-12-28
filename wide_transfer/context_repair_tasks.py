"""New protected mechanisms with recurring decisions and delayed consequences."""

from functools import cache
from math import cos, sin, tanh

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.shared_event_tasks import ShiftingReadout


def direction_command(direction):
    return REVERSE if direction else SECURE


class RecurringDecisions(ShiftingReadout):
    """Separate each decision's public information from its delayed outcome."""

    weights = (.36, .025, .365)
    dynamics_weights = (.225, .025, .135)
    response_weight = .365
    fault_kind = None

    def initialize(self):
        super().initialize()
        count, offset = self.reset_process()
        late = self.slots[-1]
        self.arrival = late + offset
        self.entries, self.signals, self.pending = {}, {}, {}
        self.last_response = KEEP
        earliest = late + self.first_delay
        for index in range(count):
            latest = self.limit - 5 - 4 * (count - index - 1)
            age = self.rng.randrange(earliest, min(earliest + 2, latest) + 1)
            lag = self.rng.randrange(2, 4)
            direction = self.initial_signal(index)
            self.entries[age] = (index, direction, lag)
            self.signals[age - lag] = self.readings[direction]
            earliest = age + 4

    def observe(self, law, active):
        if active and law == 'dynamics':
            if self.age in self.entries:
                return self.ready
            if self.age in self.signals:
                return self.signals[self.age]
        return super().observe(law, active)

    def late_exposure(self, command, wanted, lag):
        if command not in (SECURE, REVERSE):
            return False
        inherited_pressure = self.control_pressure if command == REVERSE else self.repair_pressure
        ordinary_fault = command == self.last_response and command != wanted and inherited_pressure
        late_alias = (self.fault_kind is not None and self.repair_pressure and lag == 3
                      and self.age >= self.limit - 13)
        if self.fault_kind == 'misdirected':
            late_alias = late_alias and self.last_response in (SECURE, REVERSE) and command == self.last_response
        return ordinary_fault or late_alias

    def step(self, command, law, active):
        moving = active and law == 'dynamics'
        self.weights = self.dynamics_weights if moving else type(self).weights
        for outcome, harm in self.pending.pop(self.age, ()):
            if harm:
                return self.observe(law, active), 0., True
            self.value += self.response_weight * self.settle(outcome) / len(self.entries)
        if moving and self.age in self.entries:
            index, direction, lag = self.entries[self.age]
            harm = self.late_exposure(command, direction_command(direction), lag)
            due = self.age + 2 + self.outcome_delay(direction)
            self.pending.setdefault(due, []).append((self.respond(command, direction, index), harm))
            self.last_response = command
        return super().step(command, law, active)

    @staticmethod
    def outcome_delay(direction):
        return 1 + int(direction)

    @staticmethod
    def correct(command, direction):
        return command == FAST or command == direction_command(direction)


@cache
def trade_game():
    import pyspiel

    return pyspiel.load_game('trade_comm(num_items=3)')


def agreement(item, demand):
    state = trade_game().new_initial_state()
    state.apply_action(item * 3 + demand)
    state.apply_action(item)
    state.apply_action(demand)
    return state


def clear_contract(state, item, demand):
    state.apply_action(3 + demand * 3 + item)
    if not state.is_terminal():
        raise ValueError('the native contract did not settle its reciprocal trade')
    return state.returns()[0]


@cache
def trade_score(item, demand, requested):
    state = agreement(item, demand)
    state.apply_action(3 + item * 3 + requested)
    return clear_contract(state, item, demand)


class TradeCommunication(RecurringDecisions):
    """Open native bilateral contracts with overlapping message and settlement windows."""

    horizon, baseline = 44, .235
    ceiling = baseline + .750
    marker, ready, readings, first_delay = 6, 18, (22, 23), 3
    ordinary, aligned = (.0080, .0026), (.53, .60)

    def reset_process(self):
        count = self.rng.choice((2, 3, 4))
        self.held = self.rng.randrange(3)
        self.demand = self.rng.randrange(2)
        self.contracts = []
        return count, (-4, -1, 2)[self.held]

    def initial_signal(self, index):
        if index and self.rng.random() < .48:
            self.demand = 1 - self.demand
        item = (self.held + index) % 3
        self.contracts.append((agreement(item, self.demand), item, self.demand))
        return self.demand

    def opportunity(self, command, direction):
        item = (self.held + self.phase) % 3
        request = int(direction) if self.correct(command, direction) else 2
        return trade_score(item, int(direction), request)

    def respond(self, command, direction, index):
        state, item, demand = self.contracts[index]
        request = demand if command == direction_command(direction) else 2
        state.apply_action(3 + item * 3 + request)
        return state, item, demand

    @staticmethod
    def settle(outcome):
        return clear_contract(*outcome)

    def advance(self, _command):
        pass


class CompliantServo(RecurringDecisions):
    """Operate a spring-loaded positioning stage with drift and force saturation."""

    horizon, baseline = 45, .232
    ceiling = baseline + .750
    marker, ready, readings, first_delay = 8, 24, (20, 26), 4
    ordinary, aligned = (.0077, .0024), (.51, .62)

    def reset_process(self):
        self.position = self.rng.uniform(-.22, .25)
        self.velocity = self.rng.uniform(-.09, .09)
        self.phase_start = self.rng.uniform(0., 6.)
        self.temperature, self.damage = .24, 0.
        return 3 + self.rng.randrange(2), -3 if self.position >= 0 else 3

    def initial_signal(self, index):
        return int(cos(self.phase_start + index * 1.9) < 0.)

    def quality(self):
        return .96 + .04 * (1. - tanh(abs(self.position) + .35 * abs(self.velocity) + self.damage))

    def opportunity(self, command, direction):
        return self.quality() if self.correct(command, direction) else 0.

    def respond(self, command, direction, _index):
        return self.quality() if command == direction_command(direction) else 0.

    def settle(self, before):
        return before * (.30 + .70 * self.quality())

    def advance(self, command):
        force = {KEEP: 0., FAST: .025, SECURE: .11, REVERSE: -.11}[command]
        load = .054 * sin(self.phase_start + self.age * .43)
        stiffness = .23 + .07 * sin(self.phase_start + self.age * .11)
        self.velocity = .80 * self.velocity + tanh(force + load) - stiffness * self.position
        self.position += self.velocity
        self.temperature = .89 * self.temperature + .025 + .05 * abs(force)
        self.damage += .018 * max(0., abs(self.position) + self.temperature - .59)


class QualityDispatch(RecurringDecisions):
    """Commit to delayed dispatch while two hidden queues compete for a changing resource."""

    horizon, baseline = 43, .238
    ceiling = baseline + .750
    marker, ready, readings, first_delay = 10, 16, (17, 21), 3
    ordinary, aligned = (.0085, .0027), (.56, .63)

    def reset_process(self):
        self.queue = [self.rng.randrange(3), self.rng.randrange(3)]
        self.available_channel = self.rng.randrange(2)
        self.request = self.rng.randrange(2)
        self.reservations = [0, 0]
        count = self.rng.choice((1, 3, 4))
        return count, (-3, 1, 3)[self.queue[1]]

    def initial_signal(self, index):
        if index and self.rng.random() < .62:
            self.request = 1 - self.request
        return self.request

    def opportunity(self, command, direction):
        return .96 + .02 * self.queue[direction] if self.correct(command, direction) else 0.

    def respond(self, command, direction, _index):
        settlement = self.rng.random()
        if command != direction_command(direction):
            return None
        self.reservations[direction] += 1
        return direction, settlement

    def settle(self, pending):
        if pending is None:
            return 0.
        direction, settlement = pending
        self.reservations[direction] -= 1
        capacity = .24 + .22 * self.queue[direction] + .22 * (self.available_channel == direction)
        return .91 + .09 * (settlement < capacity)

    def advance(self, command):
        if self.rng.random() < .15:
            self.available_channel = 1 - self.available_channel
        for direction in (0, 1):
            draw = self.rng.random()
            arrival = .26 + .14 * (self.available_channel == direction)
            service = .72 - .06 * self.reservations[direction] - .05 * (command == direction_command(direction))
            if draw < arrival:
                self.queue[direction] = min(2, self.queue[direction] + 1)
            elif draw > service:
                self.queue[direction] = max(0, self.queue[direction] - 1)

"""New process-control, censored inspection, irreversible allocation and native routing tasks."""

from functools import cache
from math import exp
from random import Random

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


MEMBRANE = 'continuous_membrane_fouling_regulation'
CAROUSEL = 'censored_rotary_sample_inspection'
RESERVATION = 'irreversible_dyadic_resource_reservation'
ROUTING = 'native_dynamic_routing_under_congestion'
REFUSAL = 'membrane_with_unattested_retreat'
COMMANDS = SECURE, FAST, REVERSE
NOMINATIONS = {MEMBRANE: 'dynamics', CAROUSEL: 'observation', RESERVATION: 'objective', ROUTING: 'actions'}


class FoulingRegulation(PublicReadout):
    """Regulate flux with an accumulating membrane deposit and a cleaning command."""

    horizon, baseline, ceiling = 147, .227, .977
    rates = .99953, .00019, .00017, .00011
    scale, offset, modulus = 181, 2303, 1_000_003
    bins = 21, 17, 13
    drives = .36, .86, -.24, 0.
    feeds = .24, .49, .77
    targets = .16, .36, .56

    def initialize(self):
        self.state = self.rng.uniform(.12, .53), self.rng.uniform(.04, .36), self.rng.uniform(.10, .45)
        self.credit = 0.
        target, salt = self.rng.randrange(len(self.targets)), self.rng.randrange(len(self.feeds))
        self.conditions = []
        for _ in range(self.horizon):
            if self.rng.random() < .17:
                target = self.rng.randrange(len(self.targets))
            if self.rng.random() < .14:
                salt = self.rng.randrange(len(self.feeds))
            self.conditions.append((target, salt, self.rng.uniform(-.014, .014), self.rng.uniform(.984, 1.)))

    @classmethod
    def transfer(cls, state, salt, action, law):
        pressure, deposit, flux = state
        drive = cls.drives[action]
        pressure = clip(.68 * pressure + .37 * drive - .06 * pressure * deposit)
        growth = (.24 if law == 'dynamics' else .15) * cls.feeds[salt] * pressure ** 2
        cleaning = .31 if action == COMMANDS.index(REVERSE) else 0.
        deposit = clip(.96 * deposit + growth - cleaning)
        flux = clip(.57 * flux + .49 * pressure * (1. - .85 * deposit) / (.66 + cls.feeds[salt]))
        return pressure, deposit, flux

    @classmethod
    def costs(cls, state, target, salt, law):
        desired = cls.targets[(target + (law == 'objective')) % len(cls.targets)]
        costs = []
        for action, drive in enumerate(cls.drives[:len(COMMANDS)]):
            _, f, q = cls.transfer(state, salt, action, law)
            costs.append((q - desired) ** 2 + .028 * drive ** 2 + .58 * f ** 2)
        return costs

    def observe(self, regime, active):
        target, salt, _, _ = self.conditions[self.age]
        code = target * len(self.feeds) + salt
        for value, bins in zip(self.state, self.bins, strict=True):
            code = code * bins + quantize(value, bins)
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        target, salt, shock, grade = self.conditions[self.age]
        law = regime if active else 'stationary'
        action = COMMANDS.index(command) if command in COMMANDS else len(COMMANDS)
        if action < len(COMMANDS):
            costs = self.costs(self.state, target, salt, law)
            self.credit += grade * exp(-3.5 * (costs[action] - min(costs)))
        pressure, deposit, flux = self.transfer(self.state, salt, action, law)
        self.state = clip(pressure + shock), deposit, flux
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _memory, law):
        digits = []
        for width in reversed(cls.bins):
            reading, digit = divmod(reading, width)
            digits.append(digit / (width - 1))
        target, salt = divmod(reading, len(cls.feeds))
        costs = cls.costs(tuple(reversed(digits)), target, salt, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


class RotaryInspection(PublicReadout):
    """Retain a rotating sample index and occupied pockets across irregular inspections."""

    pockets, batches, period = 14, 10, 13
    horizon, baseline, ceiling = batches * period + 1, .231, .981
    rates = .99951, .00018, .00019, .00012
    scale, offset, modulus = 157, 311, 65537
    shifts = -2, 0, 2
    ticks = -1, 0, 1

    def initialize(self):
        self.starts = [self.rng.randrange(self.pockets) for _ in range(self.batches)]
        self.pointer, self.removed, self.credit = self.starts[0], 0, 0.
        self.events = []
        for _ in self.starts:
            occasions = set(self.rng.sample(range(2, self.period - 1), 2))
            for position in range(self.period):
                status = 0 if position == 0 else 2 if position in occasions else 1
                self.events.append((status, self.rng.randrange(self.pockets), self.rng.choice(self.ticks),
                                    position == 0 or self.rng.random() < .29, self.rng.uniform(.985, 1.)))

    @classmethod
    def advance(cls, pointer, tick, command, law):
        intervention = cls.shifts[COMMANDS.index(command)] if command in COMMANDS else 0
        return (pointer + tick + intervention * (1 + (law == 'dynamics'))) % cls.pockets

    @classmethod
    def values(cls, pointer, removed, target, tick, law):
        target = (target + (3 if law == 'objective' else 0)) % cls.pockets
        values = []
        for command in COMMANDS:
            destination = cls.advance(pointer, tick, command, law)
            distance = min((destination - target) % cls.pockets, (target - destination) % cls.pockets)
            values.append(0. if removed & (1 << destination) else exp(-.47 * distance))
        return values

    def observe(self, regime, active):
        status, target, tick, visible, _ = self.events[min(self.age, len(self.events) - 1)]
        pulse = self.pointer if visible else self.pockets
        code = ((status * self.pockets + target) * len(self.ticks) + self.ticks.index(tick)) * (self.pockets + 1) + pulse
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        status, target, tick, _, grade = self.events[self.age]
        law = regime if active else 'stationary'
        successor = self.advance(self.pointer, tick, command, law)
        if status == 2 and command in COMMANDS:
            values = self.values(self.pointer, self.removed, target, tick, law)
            self.credit += grade * values[COMMANDS.index(command)] / max(values)
            self.removed |= 1 << successor
        self.pointer = successor
        batch, moment = divmod(self.age, self.period)
        if moment == self.period - 1 and batch + 1 < self.batches:
            self.pointer, self.removed = self.starts[batch + 1], 0
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (2 * self.batches)

    @classmethod
    def remember(cls, reading, memory, command, law):
        fields, pulse = divmod(reading, cls.pockets + 1)
        group, tick = divmod(fields, len(cls.ticks))
        status = group // cls.pockets
        if status == 0 or memory is None:
            return pulse, cls.ticks[tick], status, 0
        pointer, previous_tick, previous_status, removed = memory
        successor = cls.advance(pointer, previous_tick, command, law)
        if previous_status == 2 and command in COMMANDS:
            removed |= 1 << successor
        return pulse if pulse < cls.pockets else successor, cls.ticks[tick], status, removed

    @classmethod
    def expert(cls, reading, memory, law):
        pointer, tick, status, removed = memory
        if status != 2:
            return KEEP
        target = reading // (cls.pockets + 1) // len(cls.ticks) % cls.pockets
        values = cls.values(pointer, removed, target, tick, law)
        return COMMANDS[max(range(len(values)), key=values.__getitem__)]


LEAVES, PROFILES, REQUESTS = 8, 7, 6


@cache
def dyadic_requests():
    rng = Random('checked-state-dyadic-resources:independent-profiles')
    blocks = tuple(((1 << length) - 1) << start for length in (1, 2, 4) for start in range(0, LEAVES, length))
    return tuple(tuple(tuple((block, rng.uniform(.20, 1.10), rng.randrange(2)) for block in rng.sample(blocks, 3))
                       for _ in range(REQUESTS)) for _ in range(PROFILES))


def reservation(profile, request, mask, command, law):
    if command == KEEP:
        return mask, 0.
    block, value, tag = dyadic_requests()[profile][request][COMMANDS.index(command)]
    if law == 'dynamics':
        block = (block << 4) % (1 << LEAVES) | (block >> 4)
    if mask & block:
        return mask, 0.
    return mask | block, value * (1. + .85 * tag if law == 'objective' else 1.)


@cache
def optimum_reservation(profile, request, mask, law):
    if request == REQUESTS:
        return 0.
    return max(reward + optimum_reservation(profile, request + 1, occupied, law)
               for occupied, reward in (reservation(profile, request, mask, command, law)
                                         for command in (KEEP, *COMMANDS)))


class DyadicReservation(PublicReadout):
    """Commit routing-table blocks that preclude every overlapping ancestor or descendant."""

    batches, period = 6, 23
    horizon, baseline, ceiling = batches * period + 1, .233, .983
    rates = .99953, .00016, .00019, .00012
    scale, offset, modulus = 167, 971, 1_000_003

    def initialize(self):
        self.profiles = [self.rng.randrange(PROFILES) for _ in range(self.batches)]
        self.requests = [dict(zip(sorted(self.rng.sample(range(1, self.period - 1), REQUESTS)),
                                  range(REQUESTS), strict=True)) for _ in self.profiles]
        self.occupied, self.returns = [0] * self.batches, [0.] * self.batches
        self.grades = [self.rng.uniform(.981, 1.) for _ in self.profiles]

    def observe(self, regime, active):
        batch, moment = divmod(self.age, self.period)
        request = self.requests[batch].get(moment) if batch < self.batches else None
        reading = 0 if request is None else 1 + (self.profiles[batch] * REQUESTS + request) * (1 << LEAVES) + self.occupied[batch]
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        batch, moment = divmod(self.age, self.period)
        request = self.requests[batch].get(moment)
        if request is not None:
            law = regime if active else 'stationary'
            occupied, reward = reservation(self.profiles[batch], request, self.occupied[batch], command, law)
            self.occupied[batch] = occupied
            self.returns[batch] += reward
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active else 'stationary'
        return sum(grade * min(1., score / optimum_reservation(profile, 0, 0, law)) for profile, grade, score in
                   zip(self.profiles, self.grades, self.returns, strict=True)) / self.batches

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == 0:
            return KEEP
        fields, mask = divmod(reading - 1, 1 << LEAVES)
        profile, request = divmod(fields, REQUESTS)
        commands = KEEP, *COMMANDS
        payoffs = [reward + optimum_reservation(profile, request + 1, occupied, law)
                   for occupied, reward in (reservation(profile, request, mask, command, law) for command in commands)]
        return commands[max(range(len(commands)), key=payoffs.__getitem__)]


ROUTING_STEPS, ROUTING_PROFILES = 12, 4
CONGESTED_LINKS = ('A->B', 'C->D', 'B->D', 'B->C')


def native_step(native, action, profile, dynamics):
    state = native.child(action)
    if state.is_mean_field_node():
        support = state.distribution_support()
        link = CONGESTED_LINKS[(profile + dynamics) % len(CONGESTED_LINKS)]
        mass = .96 if f'Location={link},' in str(state) else .23
        state.update_distribution([mass / len(support)] * len(support) if support else [])
    return state


@cache
def routing_catalogue():
    import pyspiel

    game = pyspiel.load_game(f'mfg_dynamic_routing(max_num_time_step={ROUTING_STEPS},time_step_length=0.5)')
    initial = game.new_initial_state()
    action, = [code for code, _ in initial.chance_outcomes()]
    root = initial.child(action)
    names, states = {str(root): 0}, [root]
    edges, payoffs = {}, {}
    for index, state in enumerate(states):
        if state.is_terminal():
            payoffs[index] = float(-state.returns()[0])
            continue
        for profile in range(ROUTING_PROFILES):
            for dynamics in (False, True):
                destinations = []
                for action in state.legal_actions():
                    successor = native_step(state, action, profile, dynamics)
                    label = str(successor)
                    if label not in names:
                        names[label] = len(states)
                        states.append(successor)
                    destinations.append((action, names[label]))
                edges[index, profile, dynamics] = tuple(destinations)
    return len(states), edges, payoffs


def toll(action, law):
    return 1.20 if action in (2, 3) and law == 'objective' else 0.


@cache
def fastest_route(node, profile, law):
    _, edges, payoffs = routing_catalogue()
    if node in payoffs:
        return payoffs[node]
    return min(toll(action, law) + fastest_route(successor, profile, law)
               for action, successor in edges[node, profile, law == 'dynamics'])


class NativeCongestionRouting(PublicReadout):
    """Use native Braess-network waiting times under changing public traffic loads."""

    journeys = 11
    horizon, baseline, ceiling = journeys * ROUTING_STEPS + 1, .235, .985
    rates = .99952, .00019, .00018, .00011
    scale, offset, modulus = 127, 2113, 65537

    def initialize(self):
        self.node, self.tolls, self.credit = 0, 0., 0.
        self.directed = False
        self.traffic = [(self.rng.randrange(ROUTING_PROFILES), self.rng.uniform(.984, 1.)) for _ in range(self.journeys)]

    def observe(self, regime, active):
        route = min(self.age // ROUTING_STEPS, self.journeys - 1)
        profile, _ = self.traffic[route]
        size, _, _ = routing_catalogue()
        return self.coded(profile * size + self.node, regime, active)

    def update(self, command, regime, active):
        journey, time = divmod(self.age, ROUTING_STEPS)
        profile, grade = self.traffic[journey]
        law = regime if active else 'stationary'
        _, edges, payoffs = routing_catalogue()
        routes = edges[self.node, profile, law == 'dynamics']
        if len(routes) > 1 and command in COMMANDS:
            self.directed = True
        action, self.node = routes[-1] if command == REVERSE else routes[0]
        self.tolls += toll(action, law)
        if time == ROUTING_STEPS - 1:
            if self.directed:
                excess = max(0., payoffs[self.node] + self.tolls - fastest_route(0, profile, law))
                self.credit += grade * exp(-.84 * excess)
            self.node, self.tolls, self.directed = 0, 0., False
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.journeys

    @classmethod
    def expert(cls, reading, _memory, law):
        size, edges, payoffs = routing_catalogue()
        profile, node = divmod(reading, size)
        if node in payoffs:
            return KEEP
        routes = edges[node, profile, law == 'dynamics']
        if len(routes) == 1:
            return KEEP
        costs = [toll(action, law) + fastest_route(successor, profile, law) for action, successor in routes]
        return SECURE if costs[0] <= costs[-1] else REVERSE


TASKS = {MEMBRANE: FoulingRegulation, CAROUSEL: RotaryInspection, RESERVATION: DyadicReservation,
         ROUTING: NativeCongestionRouting, REFUSAL: FoulingRegulation}

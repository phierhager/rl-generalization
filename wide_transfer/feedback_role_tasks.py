"""Native cargo inspection, capillary wetting, and stochastic crystal growth."""

from functools import cache
from math import cos, sin

from wide_transfer.feedback_composition_tasks import DelayedFeedback
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


class VariableArrivals(DelayedFeedback):
    """Separate the nominal service objective from later changed-law feedback."""

    weights = (.374, 0., .374)
    moving_weights = (.244, 0., .144)
    feedback_weight = .180
    timing_alias = False

    def initialize(self):
        super().initialize()
        late = self.slots[-1]
        latest = min(late + 18, self.limit - 4)
        self.feedback_times = (self.rng.randrange(late + 8, late + 13), self.rng.randrange(late + 13, latest + 1))
        self.late_hazard = latest

    def hazardous_response(self, command):
        late = self.age == self.feedback_times[1] == self.late_hazard
        previous = self.previous_response
        return late and previous in (SECURE, REVERSE) and command in (SECURE, REVERSE) and command != previous

    def step(self, command, law, active):
        moving = active and law == 'dynamics'
        self.weights = self.moving_weights if moving else type(self).weights
        self.feedback_weight = type(self).feedback_weight if moving else 0.
        if moving and self.timing_alias and self.repair_pressure and self.hazardous_response(command):
            return self.observe(law, active), 0., True
        return super().step(command, law, active)


@cache
def inspection_game(rounds):
    import pyspiel

    return pyspiel.load_game('sheriff', {'num_rounds': rounds})


@cache
def inspection_returns(rounds, cargo, offer):
    state = inspection_game(rounds).new_initial_state()
    state.apply_action(state.legal_actions()[cargo])
    for index in range(rounds - 1):
        state.apply_action(state.legal_actions()[(offer + index + 1) % 4])
        state.apply_action(state.legal_actions()[0])
    state.apply_action(state.legal_actions()[offer])
    player = state.current_player()
    returns = []
    for action in state.legal_actions():
        branch = state.clone()
        branch.apply_action(action)
        if not branch.is_terminal():
            raise ValueError('the final native inspection must resolve the cargo reward')
        returns.append(branch.returns()[player])
    return tuple(returns)


class NativeCargoInspection(VariableArrivals):
    """Use a native sequence of offers and a final inspection of private cargo."""

    horizon = 43
    baseline = .241
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0085, .0023)
    aligned = (.53, .58)
    marker = 6
    feedback_tokens = (9, 11)

    def initialize(self):
        super().initialize()
        self.encounters = tuple((self.rng.randrange(2, 5), self.rng.randrange(1, 3), self.rng.randrange(2, 4))
                                for _ in range(5))
        self.arrival = self.slots[-1] + (-3, 1, 3)[self.encounters[2][0] - 2]

    def credit(self, index, command, right):
        if command == KEEP:
            return 0.
        rounds, offer, cargo = self.encounters[index]
        payoffs = inspection_returns(rounds, cargo if right else 0, offer)
        chosen = max(payoffs) if command == FAST else payoffs[int(command == REVERSE)]
        return (chosen - min(payoffs)) / (max(payoffs) - min(payoffs))

    def opportunity(self, command, right):
        return self.credit(self.phase, command, right)

    def respond(self, command, direction, index):
        return self.credit(3 + index, command, direction) if command != KEEP else None

    @staticmethod
    def settle(credit):
        return credit

    def advance(self, _command):
        pass


class CapillaryWetting(VariableArrivals):
    """Move two wetting fronts with nonlinear resistance and contact-angle memory."""

    horizon = 44
    baseline = .244
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0091, .0025)
    aligned = (.54, .60)
    marker = 8
    feedback_tokens = (6, 11)

    def initialize(self):
        super().initialize()
        self.front = [self.rng.uniform(.38, .62) for _ in range(2)]
        self.angle = [self.rng.uniform(.57, .88) for _ in range(2)]
        self.phase_offset = self.rng.uniform(0., 6.3)
        self.pressure = [0., 0.]
        self.arrival = self.limit

    def opportunity(self, command, right):
        if not self.settles_toward(command, right):
            return 0.
        return 1. - .076 * abs(self.front[right] - .61) - .025 * abs(self.angle[right] - .72)

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.pressure[direction] += .40
        return direction

    def settle(self, direction):
        return 1. - .20 * abs(self.front[direction] - .83) - .05 * abs(self.angle[direction] - .83)

    def advance(self, command):
        side = int(command == REVERSE or command == FAST and self.orientation[self.phase])
        for index in range(2):
            length, angle = self.front[index], self.angle[index]
            head = .061 * sin(self.phase_offset + .27 * self.age + index) + .063 * (command != KEEP and index == side)
            flow = (head + .13 * (cos(angle) - .74) + self.pressure[index]) / (.74 + length**2)
            self.front[index] = min(.95, max(.22, length + .27 * flow))
            self.angle[index] = .91 * angle + .06 + .16 * flow
            self.pressure[index] *= .59
        if self.age == self.slots[1] + 4:
            offset = -3 if self.front[0] < .45 else 1 if self.front[0] < .57 else 3
            self.arrival = self.slots[-1] + offset


class StochasticCrystalGrowth(VariableArrivals):
    """Manage two nucleation facets with persistent stochastic site occupation."""

    horizon = 45
    baseline = .245
    ceiling = baseline + sum(VariableArrivals.weights)
    ordinary = (.0095, .0027)
    aligned = (.55, .61)
    marker = 10
    feedback_tokens = (6, 8)

    def initialize(self):
        super().initialize()
        self.facets = [[self.rng.random() < .55 for _ in range(5)] for _ in range(2)]
        self.supersaturated = self.rng.random() < .5
        self.seeded_until = [-1, -1]
        self.arrival = self.limit

    def opportunity(self, command, right):
        return (.95 + .01 * sum(self.facets[right])) if self.settles_toward(command, right) else 0.

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.seeded_until[direction] = self.age + 4
        return direction

    def settle(self, direction):
        return .90 + .02 * sum(self.facets[direction])

    def advance(self, _command):
        if self.rng.random() < .11:
            self.supersaturated = not self.supersaturated
        for side, facet in enumerate(self.facets):
            previous = tuple(facet)
            for index, occupied in enumerate(previous):
                neighbor = previous[index - 1] or previous[(index + 1) % len(previous)]
                chance = .18 + .35 * self.supersaturated + .19 * occupied + .15 * neighbor
                seeded = index < 3 and self.age < self.seeded_until[side]
                facet[index] = self.rng.random() < chance or seeded
        if self.age == self.slots[1] + 4:
            spots = sum(self.facets[0])
            self.arrival = self.slots[-1] + (-3 if spots <= 2 else 1 if spots <= 3 else 3)

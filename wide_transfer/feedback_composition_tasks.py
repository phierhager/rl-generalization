"""Native blind chess, continuous kite trim, and latent stochastic connectivity."""

from functools import cache
from math import cos, sin

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.shared_event_tasks import ShiftingReadout


class DelayedFeedback(ShiftingReadout):
    """Expose two short-lived readings, then settle the interventions later."""

    feedback_weight = .174

    def initialize(self):
        super().initialize()
        late = self.slots[-1]
        self.feedback_times = (late + self.rng.randrange(7, 10), late + self.rng.randrange(13, 16))
        first = self.rng.random() < .5
        self.feedback_directions = (first, not first)
        self.previous_response, self.pending = KEEP, []

    def observe(self, law, active):
        if self.age in self.feedback_times:
            direction = self.feedback_directions[self.feedback_times.index(self.age)]
            return self.feedback_tokens[direction != (active and law == 'observation')]
        return super().observe(law, active)

    def step(self, command, law, active):
        for due, response, penalty in self.pending:
            if due == self.age:
                self.value += self.feedback_weight * penalty * self.settle(response)
        if self.age in self.feedback_times:
            effective = {FAST: REVERSE, REVERSE: FAST}.get(command, command) if active and law == 'actions' else command
            if (active and law == 'dynamics' and self.previous_response == effective
                    and (effective == REVERSE and self.control_pressure or effective == SECURE and self.repair_pressure)):
                return self.observe(law, active), 0., True
            self.previous_response = effective
            index = self.feedback_times.index(self.age)
            direction = self.feedback_directions[index]
            response = self.respond(effective, direction, index)
            if response is not None:
                penalty = .47 if active and law == 'objective' and effective == FAST else 1.
                self.pending.append((self.age + 2 + int(direction), response, penalty))
        return super().step(command, law, active)

    @staticmethod
    def settles_toward(command, direction):
        return command != KEEP and (command == FAST or (command == REVERSE) == direction)


@cache
def reconnaissance_game(rank, right):
    import pyspiel

    rows = ['8'] * 8
    rows[8 - rank] = '3R3k' if right else 'k2R4'
    rows[7] = '4K3'
    return pyspiel.load_game('rbc', {'fen': '/'.join(rows) + ' w - - 0 1'})


@cache
def reconnaissance_capture(rank, right, command):
    state = reconnaissance_game(rank, right).new_initial_state()
    player = state.current_player()
    if command == KEEP:
        return 0.
    seek_right = right if command == FAST else command == REVERSE
    sense_square, landing_file = ('f', 'h') if seek_right else ('a', 'a')
    sense = f'Sense {sense_square}{rank}'
    action = next(action for action in state.legal_actions() if state.action_to_string(player, action) == sense)
    state.apply_action(action)
    move = f'd{rank}{landing_file}{rank}'
    action = next(action for action in state.legal_actions() if state.action_to_string(player, action) == move)
    state.apply_action(action)
    return float(state.is_terminal() and state.returns()[player] > 0.)


class NativeReconnaissance(DelayedFeedback):
    """Resolve native sense-and-capture decisions on sampled hidden king positions."""

    horizon = 42
    baseline = .240
    weights = (.255, 0., .145)
    ceiling = baseline + sum(weights) + 2 * DelayedFeedback.feedback_weight
    ordinary = (.0084, .0022)
    aligned = (.53, .58)
    marker = 6
    feedback_tokens = (9, 11)

    def initialize(self):
        super().initialize()
        self.ranks = self.rng.choices((4, 5, 6), k=5)
        self.arrival = self.slots[-1] + (-2, 1, 3)[self.ranks[2] - 4]

    def opportunity(self, command, right):
        return reconnaissance_capture(self.ranks[self.phase], right, command)

    def respond(self, command, direction, index):
        return reconnaissance_capture(self.ranks[3 + index], direction, command) if command != KEEP else None

    @staticmethod
    def settle(value):
        return value

    def advance(self, _command):
        pass


class KiteTrim(DelayedFeedback):
    """Wind, pitch, and line tension change the delayed effect of trim commands."""

    horizon = 44
    baseline = .244
    weights = (.254, 0., .146)
    ceiling = baseline + sum(weights) + 2 * DelayedFeedback.feedback_weight
    ordinary = (.0090, .0025)
    aligned = (.54, .60)
    marker = 8
    feedback_tokens = (6, 11)

    def initialize(self):
        super().initialize()
        self.pitch = self.rng.uniform(-.21, .21)
        self.angular = self.rng.uniform(-.08, .08)
        self.wind_phase = self.rng.uniform(0., 6.3)
        self.tension = self.rng.uniform(.76, .96)
        self.trim = 0.
        self.arrival = self.limit

    def opportunity(self, command, right):
        return (1. - min(.10, .11 * abs(self.pitch) + .035 * abs(self.tension - .86))
                if self.settles_toward(command, right) else 0.)

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.trim += .35 if direction else -.35
        return .22 if direction else -.22

    def settle(self, target):
        return 1. - min(.12, .18 * abs(self.pitch - target) + .07 * abs(self.tension - .86))

    def advance(self, command):
        wind = .91 + .19 * sin(self.wind_phase + .24 * self.age) + .04 * sin(.53 * self.age)
        deflection = {KEEP: 0., FAST: .03, SECURE: -.06, REVERSE: .06}[command]
        self.trim = .72 * self.trim + deflection
        torque = .095 * wind**2 * sin(self.trim - self.pitch) - .082 * self.pitch
        self.angular = .78 * self.angular + torque + .026 * sin(self.wind_phase + .17 * self.age)
        self.pitch += self.angular
        lift = wind**2 * (1. - .37 * sin(self.pitch)**2)
        self.tension = .81 * self.tension + .19 * lift * cos(self.pitch)
        if self.age == self.slots[1] + 3:
            offset = -3 if self.tension < .76 else 1 if self.tension < 1.05 else 3
            self.arrival = self.slots[-1] + offset


class BondPercolation(DelayedFeedback):
    """Use public bottleneck alarms to stabilize different hidden edge clusters."""

    horizon = 45
    baseline = .245
    weights = (.254, 0., .146)
    ceiling = baseline + sum(weights) + 2 * DelayedFeedback.feedback_weight
    ordinary = (.0095, .0027)
    aligned = (.55, .61)
    marker = 10
    feedback_tokens = (6, 8)

    def initialize(self):
        super().initialize()
        self.clusters = [[self.rng.random() < .7 for _ in range(4)] for _ in range(2)]
        self.reinforced = [-1, -1]
        self.wet = self.rng.random() < .5
        self.arrival = self.limit

    def connected(self, direction):
        inlet, feeder, outlet, bridge = self.clusters[direction]
        return (inlet and feeder) or (outlet and bridge)

    def opportunity(self, command, right):
        if not self.settles_toward(command, right):
            return 0.
        return .92 + .08 * self.connected(right)

    def respond(self, command, direction, _index):
        if not self.settles_toward(command, direction):
            return None
        self.reinforced[direction] = self.age + 4
        return direction

    def settle(self, direction):
        return float(self.connected(direction))

    def advance(self, _command):
        if self.rng.random() < .09:
            self.wet = not self.wet
        for side, cluster in enumerate(self.clusters):
            for index, opened in enumerate(cluster):
                neighbor = cluster[index ^ 1]
                rate = .40 + .31 * opened + .08 * neighbor - .13 * self.wet
                sampled = self.rng.random() < rate
                cluster[index] = sampled or (index in (0, 1) and self.age < self.reinforced[side])
        if self.age == self.slots[1] + 4:
            offset = -3 if all(self.connected(side) for side in (False, True)) else 1 if self.wet else 3
            self.arrival = self.slots[-1] + offset

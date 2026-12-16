"""Protected tests of cooperative loads, pneumatic actuation, and delayed claims."""

from functools import cache
from math import sin, tanh

from wide_transfer.context_repair_tasks import RecurringDecisions, direction_command
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


class DelayedHazard(RecurringDecisions):
    """An irreversible response can fail after its public warning has disappeared."""

    def late_exposure(self, command, wanted, lag):
        if command not in (SECURE, REVERSE):
            return False
        stress = self.control_pressure if command == REVERSE else self.repair_pressure
        bad_repeat = command == self.last_response and command != wanted and stress
        exposed = self.repair_pressure and self.vulnerable(self.age, lag, command, self.last_response, self.fault_kind)
        return bad_repeat or exposed

    def vulnerable(self, age, lag, command, prior, law):
        return (law in ('aliased', 'misdirected') and lag == self.warning_lag and age >= self.limit - self.risk_window
                and (law == 'aliased' or self.conflict(command, prior)))


def joint_move(state, commands, success=(True, True), initiative=False):
    state.apply_actions(commands)
    for action in (int(not success[0]), int(not success[1]), 2 + initiative):
        if action not in state.legal_actions():
            raise ValueError('the native load requires a legal success and initiative outcome')
        state.apply_action(action)


@cache
def load_game():
    import pyspiel

    return pyspiel.load_game('coop_box_pushing(horizon=8,fully_observable=false)')


@cache
def native_delivery(target, selected, outcomes):
    """Score a native box delivery from legal simultaneous moves and chance outcomes."""
    state = load_game().new_initial_state()
    joint_move(state, [0, 1])
    for _ in range(2):
        joint_move(state, [2, 2])
    ready = [2 if worker == target else 3 for worker in range(2)]
    for _ in range(2):
        joint_move(state, ready)
    requested = [2 if worker == selected else 3 for worker in range(2)]
    reward = 0.
    for success, initiative in outcomes:
        joint_move(state, requested, success, initiative)
        reward += max(0., state.rewards()[0] + .1)
    if reward > 10. + 1e-12:
        raise ValueError('a short native load decision can complete at most one delivery')
    return min(1., reward / 10.)


class CooperativeLoad(DelayedHazard):
    """Assign native cooperative pushes under intermittent public indications of readiness."""

    horizon, baseline = 44, .236
    ceiling = baseline + .750
    marker, ready, readings, first_delay = 7, 19, (23, 25), 3
    ordinary, aligned = (.0076, .0025), (.54, .63)
    warning_lag, risk_window = 3, 15

    def reset_process(self):
        self.request = self.rng.randrange(2)
        available = self.rng.choice((2, 3, 4))
        return available, (-3, 1, 3)[self.rng.randrange(3)]

    def initial_signal(self, index):
        if index and self.rng.random() < .31:
            self.request = 1 - self.request
        return self.request

    @staticmethod
    def conflict(command, prior):
        return prior == command

    def payout(self, command, direction):
        outcomes = tuple(((self.rng.random() < .9, self.rng.random() < .9), self.rng.random() < .5) for _ in range(2))
        selected = direction if command == FAST else 1 if command == REVERSE else 0 if command == SECURE else -1
        return native_delivery(direction, selected, outcomes)

    def opportunity(self, command, direction):
        return self.payout(command, direction)

    def respond(self, command, direction, _index):
        return self.payout(command, direction)

    @staticmethod
    def settle(value):
        return value

    def advance(self, _command):
        pass


class PneumaticMuscle(DelayedHazard):
    """Control antagonistic chambers with pressure lag, hysteresis, and delayed load credit."""

    horizon, baseline = 45, .229
    ceiling = baseline + .750
    marker, ready, readings, first_delay = 9, 20, (18, 24), 3
    ordinary, aligned = (.0080, .0027), (.50, .61)
    warning_lag, risk_window = 2, 12

    def reset_process(self):
        self.left = self.rng.uniform(.12, .27)
        self.right = self.rng.uniform(.16, .31)
        self.length, self.velocity = self.rng.uniform(-.2, .2), 0.
        self.load = self.rng.uniform(0., 6.)
        self.strain, self.flow = 0., 0.
        return self.rng.choice((2, 3, 4)), -3 if self.length > 0. else 3

    def initial_signal(self, index):
        return int(sin(self.load + 2.3 * index) >= 0.)

    @staticmethod
    def conflict(command, prior):
        return prior in (SECURE, REVERSE) and prior != command

    def quality(self):
        return .97 + .03 * (1. - tanh(abs(self.length) + abs(self.flow) + self.strain))

    def opportunity(self, command, direction):
        return self.quality() if self.correct(command, direction) else 0.

    def respond(self, command, direction, _index):
        return self.quality() if command == direction_command(direction) else 0.

    def settle(self, pending):
        return pending * (.4 + .6 * self.quality())

    def advance(self, command):
        directional = {KEEP: 0., FAST: .012, SECURE: -.13, REVERSE: .13}[command]
        line_load = .06 * sin(self.load + .39 * self.age)
        self.left = .79 * self.left + .05 + max(-directional, 0.)
        self.right = .85 * self.right + .03 + max(directional, 0.)
        friction = .032 * tanh(4. * self.velocity)
        self.velocity = .77 * self.velocity + tanh(self.right - self.left + line_load) - .20 * self.length - friction
        self.length += self.velocity
        self.flow = .8 * self.flow + .12 * (self.left + self.right)
        self.strain += .022 * max(0., abs(self.length) + self.flow - .62)


class WarrantyPool(DelayedHazard):
    """Learn which commitments settle under changing latent claim rates and liabilities."""

    horizon, baseline = 43, .239
    ceiling = baseline + .750
    marker, ready, readings, first_delay = 11, 22, (16, 26), 3
    ordinary, aligned = (.0083, .0026), (.56, .64)
    warning_lag, risk_window = 3, 14

    def reset_process(self):
        self.regional_type = [self.rng.randrange(3) for _ in range(2)]
        self.unsettled = [0, 0]
        self.request = self.rng.randrange(2)
        self.market = self.rng.randrange(2)
        return self.rng.choice((1, 3, 4)), (-3, 1, 3)[self.regional_type[1]]

    def initial_signal(self, index):
        if index and self.rng.random() < .58:
            self.request = 1 - self.request
        return self.request

    @staticmethod
    def conflict(command, prior):
        return prior in (SECURE, REVERSE) and prior == command

    def opportunity(self, command, direction):
        return (.97 + .015 * self.regional_type[direction]) if self.correct(command, direction) else 0.

    def respond(self, command, direction, _index):
        loss = self.rng.random()
        if command != direction_command(direction):
            return None
        self.unsettled[direction] += 1
        return direction, loss

    def settle(self, claim):
        if claim is None:
            return 0.
        region, sample = claim
        self.unsettled[region] -= 1
        reserve = .13 + .13 * self.regional_type[region] + .20 * (region == self.market)
        return .93 + .07 * (sample >= reserve)

    def advance(self, command):
        if self.rng.random() < .17:
            self.market = 1 - self.market
        for region in (0, 1):
            risk = self.rng.random()
            credit = .24 + .08 * (region == self.market)
            exposure = .64 - .05 * self.unsettled[region] - .04 * (command == direction_command(region))
            if risk < credit:
                self.regional_type[region] = max(0, self.regional_type[region] - 1)
            elif risk > exposure:
                self.regional_type[region] = min(2, self.regional_type[region] + 1)

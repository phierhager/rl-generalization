"""Held-out native card play, torsional dynamics and noisy spin feedback."""

from functools import cache
from math import exp, sin
from random import Random

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.shared_event_tasks import ShiftingReadout


def finish_hand(state, action):
    """Score a legal first play under a fixed native continuation."""
    player = state.current_player()
    continuation = state.clone()
    continuation.apply_action(action)
    moves = 1
    while not continuation.is_terminal():
        legal = continuation.legal_actions()
        continuation.apply_action(next((move for move in legal if move), legal[0]))
        moves += 1
    return continuation.returns()[player], moves


@cache
def shedding_positions():
    import pyspiel

    game = pyspiel.load_game('dou_dizhu')
    positions = []
    for seed in range(16):
        source = Random(seed)
        state = game.new_initial_state()
        for draws in range(game.max_game_length()):
            if state.is_terminal():
                break
            if state.is_chance_node():
                deals, probabilities = zip(*state.chance_outcomes(), strict=True)
                state.apply_action(source.choices(deals, probabilities)[0])
                continue
            legal = state.legal_actions()
            if draws >= 65 and 2 <= len(legal) <= 10:
                returns = tuple(finish_hand(state, action) for action in legal)
                low, high = min(returns), max(returns, key=lambda entry: (entry[0], -entry[1]))
                if low[0] < 0. < high[0]:
                    positions.append((low[0], high[0], high[1]))
                    break
            state.apply_action(source.choice(legal))
    if len(positions) < 8:
        raise ValueError('the native card positions need variable terminal consequences')
    return tuple(positions)


class NativeShedding(ShiftingReadout):
    """A latent native hand determines the consequence and timing of a play."""

    horizon = 42
    baseline = .269
    weights = (.354, 0., .359)
    ceiling = baseline + sum(weights)
    ordinary = (.0084, .0022)
    aligned = (.53, .58)
    marker = 6

    def initialize(self):
        super().initialize()
        self.positions = self.rng.choices(shedding_positions(), k=len(self.slots))
        self.arrival = self.slots[-1] + (-3, 1, 3)[self.positions[-1][2] % 3]

    def opportunity(self, command, right):
        loss, gain, _ = self.positions[self.phase]
        left, reverse = (loss, gain) if right else (gain, loss)
        outcome = {KEEP: 0., FAST: gain, SECURE: left, REVERSE: reverse}[command]
        return float(outcome > 0.)

    def advance(self, _command):
        pass


class TorsionalDrive(ShiftingReadout):
    """Motor and load speeds couple through a nonlinear compliant shaft."""

    horizon = 44
    baseline = .278
    weights = (.350, 0., .358)
    ceiling = baseline + sum(weights)
    ordinary = (.0090, .0026)
    aligned = (.55, .61)
    marker = 8

    def initialize(self):
        super().initialize()
        self.twist = self.rng.uniform(-.45, .45)
        self.motor = self.rng.uniform(-.17, .17)
        self.load = self.rng.uniform(-.16, .16)
        self.ripple = self.rng.uniform(0., 6.3)
        self.stiffness = self.rng.uniform(.09, .17)
        self.drive = 0.
        self.arrival = self.limit

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        return max(.92, 1. - .1 * abs(self.motor - self.load) - .04 * abs(self.twist))

    def advance(self, command):
        thrust = {KEEP: 0., FAST: .065, SECURE: .049, REVERSE: -.052}[command]
        self.drive = .73 * self.drive + .27 * thrust
        link = self.stiffness * self.twist + .012 * self.twist**3
        self.motor += self.drive - .13 * self.motor - link
        self.load += link - .18 * self.load + .033 * sin(self.ripple + .27 * self.age)
        self.twist += .7 * (self.motor - self.load)
        if self.age == self.slots[1] + 3:
            residual = self.twist + .6 * self.load
            offset = -3 if residual < -.04 else 1 if residual < .04 else 3
            self.arrival = self.slots[-1] + offset


class SpinFeedback(ShiftingReadout):
    """Hidden coupled spins retain the effects of separate observations and commands."""

    horizon = 45
    baseline = .271
    weights = (.294, 0., .286)
    feedback_weight = .135
    ceiling = baseline + sum(weights) + feedback_weight
    ordinary = (.0093, .0027)
    aligned = (.54, .60)
    marker = 10
    feedback_tokens = (7, 8)

    def initialize(self):
        super().initialize()
        self.spins = tuple(self.rng.choice((-1, 1)) for _ in range(3))
        self.field = self.rng.choice((-1, 1))
        self.arrival = self.slots[-1] + (-3 if self.spins[0] == self.field else 2)
        self.feedback_times = tuple(self.slots[-1] + offset for offset in (5, 9, 13))
        self.review = None
        self.response = 0.
        self.target = self.field

    def observe(self, law, active):
        if self.age in self.feedback_times:
            positive = .8 * self.field + self.spins[0] > 0
            if active and law == 'observation':
                positive = not positive
            return self.feedback_tokens[int(positive)]
        return super().observe(law, active)

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        return .97 + .01 * sum(spin == self.field for spin in self.spins)

    def advance(self, command):
        if self.rng.random() < .13:
            self.field = -self.field
        if self.age in self.feedback_times:
            self.review, self.target = self.age + 2, self.field
            self.response = {KEEP: 0., FAST: .92, SECURE: -.92, REVERSE: .92}[command]
        old = self.spins
        local = tuple(.28 * (old[(index + 1) % 3] + old[index - 1]) + .28 * self.field + self.response
                      for index in range(3))
        self.spins = tuple(1 if self.rng.random() < 1. / (1. + exp(-2. * field)) else -1 for field in local)
        if self.age == self.review:
            if self.response * self.target > 0.:
                self.value += self.feedback_weight * sum(spin == self.target for spin in self.spins) / 9
            self.response, self.review = 0., None

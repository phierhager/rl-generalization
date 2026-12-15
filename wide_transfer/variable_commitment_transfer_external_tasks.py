"""Native pathfinding, snap-through flexure, lagged feedback and irreversible partitioning."""

from functools import cache
from math import sin
from random import Random

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers, public_state
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


NATIVE = 'native_pathfinding_two_agent_congestion'
FLEXURE = 'continuous_bistable_flexure_control'
BALANCE = 'stochastic_lagged_feedback_balance'
PARTITION = 'irreversible_component_pool_partition'
REFUSAL = 'component_partition_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', FLEXURE: 'dynamics', BALANCE: 'observation', PARTITION: 'actions'}


@cache
def remaining_values(task, profile, state, step, dynamics, alternate):
    if step == task.length(profile) or task.finished(profile, state):
        value = task.terminal(profile, state, alternate)
        return value, value
    next_states = (task.transition(profile, step, state, choice, dynamics) for choice in range(3))
    values = [remaining_values(task, profile, after, step + 1, dynamics, alternate) for after in next_states]
    return min(low for low, _ in values), max(high for _, high in values)


class VariableOffers(DelayedChallenge):
    """Expose reset-dependent opportunities with immutable prior commitments."""

    offers = (8, 21, 35, 50, 64, 79, 92, 107)
    width, profile_support = 7**len(offers), tuple(range(8))

    @classmethod
    def length(cls, profile):
        return (5, 7, 6, 8)[profile % 4]

    @staticmethod
    def finished(_profile, _state):
        return False

    def initialize(self):
        self.profile = self.rng.choice(self.profile_support)
        self.decisions = tuple(age + self.rng.randrange(3) for age in self.offers[:self.length(self.profile)])
        self.steps = self.record = self.completed = 0

    def state(self):
        return public_state(type(self), self.profile, self.record, self.steps)

    def offered(self, state):
        return self.age in self.decisions and not self.finished(self.profile, state)

    def observe(self, regime, active):
        state = self.state()
        prefix = self.profile * (1 + len(self.offers)) + self.steps
        reading = 4 * (2 * (prefix * self.width + self.record) + self.offered(state))
        reading += self.telemetry(state, regime == 'observation' and active)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.offered(self.state()):
            symbol = 0
            if command in COMMANDS:
                self.completed += 1
                symbol = 1 + COMMANDS.index(command) + 3 * (regime == 'dynamics' and active)
            self.record = 7 * self.record + symbol
            self.steps += 1
        self.fault(command)

    def quality(self, regime, active):
        if not self.steps or self.completed != self.steps:
            return 0.
        state = self.state()
        alternate, dynamics = regime == 'objective' and active, regime == 'dynamics' and active
        low, high = remaining_values(type(self), self.profile, self.initial(self.profile), 0, dynamics, alternate)
        achieved = self.terminal(self.profile, state, alternate)
        return max(0., min(1., (achieved - low) / (high - low))) if high > low else 1.

    @classmethod
    def expert(cls, reading, _memory, law):
        token, offered = divmod(reading // 4, 2)
        if not offered:
            return KEEP
        prefix, record = divmod(token, cls.width)
        profile, step = divmod(prefix, 1 + len(cls.offers))
        state = public_state(cls, profile, record, step)
        dynamics, alternate = law == 'dynamics', law == 'objective'
        outcomes = [remaining_values(cls, profile, cls.transition(profile, step, state, choice, dynamics),
                                     step + 1, dynamics, alternate)[1] for choice in range(3)]
        return COMMANDS[max(range(3), key=outcomes.__getitem__)]


GRIDS = ('A..*.B.\n.*.....\n...*...\n..*....\n.a...b.\n',
         '..B..A.\n.*.*...\n....*..\n...a...\n.b.....\n')
MOVE = ((0, 0), (0, -1), (-1, 0), (0, 1), (1, 0))


@cache
def pathfinding_game(which):
    import pyspiel

    return pyspiel.load_game('pathfinding', {'grid': GRIDS[which], 'players': 2, 'horizon': 14})


@cache
def pathfinding_state(profile, actions):
    if not actions:
        return pathfinding_game(profile // 4).new_initial_state()
    previous = pathfinding_state(profile, actions[:-1])
    last = actions[-1]
    if isinstance(last, int):
        return previous.child(last)
    state = previous.clone()
    state.apply_actions(list(last))
    return state


@cache
def locations(profile, actions):
    cells = str(pathfinding_state(profile, actions)).splitlines()[:5]
    positions = {token: (row, col) for row, text in enumerate(cells) for col, token in enumerate(text) if token in '01'}
    goals = {token: (row, col) for row, text in enumerate(GRIDS[profile // 4].splitlines())
             for col, token in enumerate(text) if token in 'AB'}
    return (positions.get('0', goals['A']), positions.get('1', goals['B'])), (goals['A'], goals['B'])


def distance(point, target):
    return sum(abs(left - right) for left, right in zip(point, target, strict=True))


def competing_move(profile, step, actions, altered):
    rng = Random(f'pathfinding-legal-traffic:{profile}:{step}')
    board = pathfinding_state(profile, actions)
    choices = board.legal_actions(1)
    if not altered:
        return rng.choice(choices)
    (our_tile, tile), (_, goal) = locations(profile, actions)
    walls = set((row, col) for row, text in enumerate(GRIDS[profile // 4].splitlines())
                for col, character in enumerate(text) if character == '*')

    def rank(choice):
        end = tuple(point + delta for point, delta in zip(tile, MOVE[choice], strict=True))
        valid = 0 <= end[0] < 5 and 0 <= end[1] < 7 and end not in walls
        return (0 if valid else 1, distance(end, goal), distance(end, our_tile), choice)

    return min(choices, key=rank)


class NativeCongestion(VariableOffers):
    """Navigate native simultaneous movement and traffic contention."""

    horizon, baseline, ceiling = 121, .223, .973
    rates, scale, offset, modulus = (.99950, .00017, .00019, .00014), 7, 4373, 2**37

    @staticmethod
    def initial(_profile):
        return ()

    @staticmethod
    def finished(profile, history):
        return pathfinding_state(profile, history).is_terminal()

    @staticmethod
    def transition(profile, step, history, action, altered):
        choices = ((2, 1, 3), (2, 0, 3), (2, 4, 1), (3, 2, 4))
        command = choices[(step + profile) % len(choices)][action]
        rival = competing_move(profile, step, history, altered)
        events = (*history, (command, rival))
        rng = Random(f'pathfinding-congestion-outcome:{profile}:{step}')
        for _ in range(8):
            after = pathfinding_state(profile, events)
            if not after.is_chance_node():
                return events
            options, weights = zip(*after.chance_outcomes(), strict=True)
            events = (*events, rng.choices(options, weights, k=1)[0])
        raise ValueError('native contention must resolve before offering the next move')

    @staticmethod
    def terminal(profile, history, alternate):
        board = pathfinding_state(profile, history)
        (ours, rival), (first, second) = locations(profile, history)
        own_gap, other_gap = distance(ours, first), distance(rival, second)
        score = board.returns()
        if alternate:
            return .08 * sum(score) - 2 * max(own_gap, other_gap) - .44 * own_gap + .15 * distance(ours, rival)
        return .19 * score[0] - 2 * own_gap - .27 * other_gap

    def telemetry(self, history, altered):
        positions, goals = locations(self.profile, history)
        return 0 if altered else min(3, distance(positions[0], goals[0]) // 2)


class BistableFlexure(IrrevocableOffers):
    """Guide a continuous snap-through mechanism across a nonlinear force barrier."""

    horizon, baseline, ceiling = 114, .224, .974
    offers = (8, 24, 41, 57, 79, 100)
    rates, scale, offset, modulus = (.99948, .00021, .00017, .00014), 197, 4327, 2147483647

    @staticmethod
    def initial(profile):
        return -.44 + .085 * profile, .04 * (profile % 3 - 1), 0., .08, 0.

    @staticmethod
    def transition(profile, step, state, action, altered):
        deflection, velocity, force, heat, work = state
        command = (-.42, .50, .08)[action]
        for tick in range((9, 6, 8, 10, 6, 11)[step]):
            force += .24 * (command - force)
            damping = (.29 if altered else .20) * (1. + .18 * heat)
            spring = (.44 if altered else .62) * (deflection - deflection ** 3)
            disturbance = .024 * sin(profile + .19 * tick + .51 * step)
            velocity += .13 * (spring + force - damping * velocity + disturbance)
            deflection += .13 * velocity
            heat = .94 * heat + .03 * abs(force * velocity)
            work += .013 * abs(force)
        return deflection, velocity, force, heat, work

    @staticmethod
    def terminal(profile, state, alternate):
        deflection, velocity, drive, heat, work = state
        target = (-.87 if alternate else .88) + .042 * (profile % 4 - 1.5)
        return -abs(deflection - target) - .34 * abs(velocity) - .09 * abs(drive) - .60 * heat - .18 * work

    def telemetry(self, state, altered):
        deflection, speed, _, heat, _ = state
        reading = heat if altered else deflection + .12 * speed
        return max(0, min(self.telemetry_size - 1, round(7 + 5 * reading)))


class LaggedBalance(DelayedChallenge):
    """Track a stochastic request using delayed state and memory of past actions."""

    horizon, baseline, ceiling = 127, .227, .977
    rates, scale, offset, modulus = (.99949, .00018, .00019, .00014), 73, 89, 283
    first_reward = 5

    def initialize(self):
        self.states = [self.rng.randrange(3)]
        targets = [self.rng.randrange(3)]
        for _ in range(self.horizon):
            targets.append(self.rng.randrange(3) if self.rng.random() < .22 else targets[-1])
        self.targets = tuple(targets)
        self.innovations = tuple(self.rng.random() < .003 for _ in range(self.horizon))
        self.sensor = tuple(self.rng.random() < .002 for _ in range(self.horizon + 1))
        self.values = tuple(self.rng.uniform(.99, 1.) for _ in range(self.horizon))
        self.credit = 0.

    @staticmethod
    def commanded(command):
        return COMMANDS.index(command) if command in COMMANDS else 0

    def observe(self, regime, active):
        lag = 3 if regime == 'observation' and active else 2
        measured = (self.states[max(0, self.age - lag)] + self.sensor[self.age]) % 3
        if regime == 'observation' and active:
            measured = (2 - measured) % 3
        return self.coded(3 * self.targets[self.age] + measured, regime, active)

    def update(self, command, regime, active):
        drift = int(regime == 'dynamics' and active)
        following = (self.states[-1] + self.commanded(command) + drift + self.innovations[self.age]) % 3
        self.states.append(following)
        target = (self.targets[self.age] + int(regime == 'objective' and active)) % 3
        if self.age >= self.first_reward and command in COMMANDS:
            self.credit += self.values[self.age] * (following == target)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1 - self.first_reward)

    @classmethod
    def remember(cls, reading, memory, last, law):
        target, sensed = divmod(reading, 3)
        if law == 'observation':
            sensed = (2 - sensed) % 3
        lag = 3 if law == 'observation' else 2
        actions = () if memory is None else (*memory[2], cls.commanded(last) + int(law == 'dynamics'))[-lag:]
        return target, sensed, actions

    @classmethod
    def expert(cls, _reading, memory, law):
        target, sensed, actions = memory
        delta = target + int(law == 'objective') - sensed - sum(actions) - int(law == 'dynamics')
        return COMMANDS[delta % 3]


JOINS = (
    ((0, 1), (0, 2), (1, 3)), ((2, 3), (1, 4), (2, 4)), ((0, 5), (2, 5), (3, 4)), ((1, 6), (4, 6), (5, 6)),
    ((0, 6), (3, 7), (5, 7)), ((1, 7), (2, 6), (4, 7)), ((0, 7), (1, 5), (6, 7)), ((1, 2), (3, 5), (2, 7)),
)


class ComponentPools(VariableOffers):
    """Pool resources by permanent joins while paying for mixed demands and connections."""

    horizon, baseline, ceiling = 120, .224, .974
    rates, scale, offset, modulus = (.99948, .00020, .00018, .00014), 5, 5033, 2**37

    @staticmethod
    def initial(_profile):
        return tuple(range(8)), 0

    @staticmethod
    def transition(profile, step, state, action, altered):
        components, penalty = state
        a, b = JOINS[step][(action + int(altered) * (step % 2)) % 3]
        joined = tuple(components[a] if label == components[b] else label for label in components)
        charge = (1 + (profile + a + 2 * b) % 4) * (2 if altered else 1)
        return joined, penalty + charge

    @staticmethod
    def terminal(profile, state, alternate):
        components, penalty = state
        buildings = tuple(tuple(i for i, label in enumerate(components) if label == group) for group in set(components))
        value = 0.
        for pool in buildings:
            supply = sum(2 + (profile + node * 3) % 6 for node in pool if node % 2 == 0)
            need = sum(1 + (2 * profile + node) % 6 for node in pool if node % 2 == 1)
            sensitive = sum((profile + node) % 3 == 0 for node in pool)
            value += (3.4 if alternate else 2.6) * min(supply, need)
            value -= (.5 if alternate else .18) * abs(supply - need) + (.48 if alternate else .30) * sensitive * len(pool)
        return value - (.14 if alternate else .25) * penalty

    def telemetry(self, state, altered):
        components, _ = state
        return 0 if altered else (self.profile * 3 + sum(label == 0 for label in components)) % 4


TASKS = {NATIVE: NativeCongestion, FLEXURE: BistableFlexure, BALANCE: LaggedBalance,
         PARTITION: ComponentPools, REFUSAL: ComponentPools}

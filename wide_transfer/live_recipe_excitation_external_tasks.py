"""New wrapped sensors, native spatial play and partially observed continuous control."""

from functools import cache
from itertools import product
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as prior
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.live_additive_recipe_external_tasks import IrreversibleLots
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


FLYWHEEL = 'compound_flywheel_phase_alignment'
CHARGE = 'pulse_charging_cell_equalization'
AMAZONS = 'native_amazons_mobility_planning'
BUOYANCY = 'partially_observed_buoyancy_depth_control'
REFUSAL = 'flywheel_alignment_without_verified_retreat'
NOMINATIONS = {FLYWHEEL: 'observation', CHARGE: 'dynamics', AMAZONS: 'actions', BUOYANCY: 'objective'}
WRAPPED = {FLYWHEEL: 'observation', CHARGE: 'dynamics'}
COMMANDS = SECURE, FAST, REVERSE


class FlywheelAlignment(IrreversibleLots):
    """Align three geared flywheels using phase differences from a local zero."""

    precision, surfaces, strokes = 14, 6, 4
    horizon, baseline, ceiling = 145, .236, .986
    rates, scale, offset, modulus = (.99951, .00020, .00017, .00012), 47, 813219, 1_000_003
    additive = (2, 0, 1), (0, 1, 2), (1, 2, 0)
    edited = (3, 0, 1), (0, 2, 1), (1, 1, 2)
    rings = 29, 31, 37

    def clear(self):
        self.origin = tuple(self.rng.randrange(ring) for ring in self.rings)
        return self.origin

    def move(self, effect):
        self.depth = tuple((angle + push) % ring for angle, push, ring in zip(self.depth, effect, self.rings, strict=True))

    def read_depth(self):
        return tuple((angle - initial) % ring for angle, initial, ring in zip(self.depth, self.origin, self.rings, strict=True))


class PulseCharging(IrreversibleLots):
    """Distribute metered charge pulses between three coupled cells."""

    precision, surfaces, strokes = 13, 6, 4
    horizon, baseline, ceiling = 149, .231, .981
    rates, scale, offset, modulus = (.99949, .00020, .00020, .00011), 71, 419, 1_200_007
    additive = (1, 1, 0), (2, 0, 1), (0, 2, 2)
    edited = (3, 1, 0), (1, 1, 2), (0, 2, 1)

    def clear(self):
        self.reservoir = 32
        return 0, 0, 0

    def move(self, effect):
        self.reservoir -= sum(effect)
        if self.reservoir < 0:
            raise ValueError('four qualified charge pulses must fit in the reservoir')
        self.depth = tuple(q + pulse for q, pulse in zip(self.depth, effect, strict=True))

    def read_depth(self):
        return self.depth

    def coded(self, observation, regime, active):
        sensor = 'observation' if regime == 'dynamics' else regime
        return super().coded(observation, sensor, active)

    @classmethod
    def expert(cls, word, state, law):
        if law == 'dynamics':
            word = (word - cls.offset) * pow(cls.scale, -1, cls.modulus) % cls.modulus
        return super().expert(word, state, law)


@cache
def amazons():
    import pyspiel

    return pyspiel.load_game('amazons', {'board_size': 6})


MOVES = ((0, 2, 0), (1, 1, 2), (2, 0, 1))
OPENINGS = ((0, 2), (1, 0), (2, 1), (1, 2), (0, 1), (2, 0))
DIRECTIONS = tuple((dx, dy) for dx, dy in product((-1, 0, 1), repeat=2) if dx or dy)


def amazons_turn(state, choice):
    for rank in MOVES[choice]:
        legal = state.legal_actions()
        state.apply_action(legal[rank * (len(legal) - 1) // 2])


def native_mobility(state):
    if state.is_terminal():
        return 100 * state.returns()[0]
    board = str(state).strip().splitlines()
    territory = [set(), set()]
    for y, line in enumerate(board):
        for x, item in enumerate(line):
            if item not in ('X', 'O'):
                continue
            space = territory[item == 'O']
            for dx, dy in DIRECTIONS:
                col, row = x + dx, y + dy
                while 0 <= row < 6 and 0 <= col < 6 and board[row][col] == '.':
                    space.add((col, row))
                    col += dx
                    row += dy
    our, opponent = territory
    return len(our - opponent) - len(opponent - our)


@cache
def native_scores(appearance, law):
    opening, opponent = divmod(appearance, 3)
    if law == 'dynamics':
        opponent = (opponent + 1) % 3
    start = amazons().new_initial_state()
    for choice in OPENINGS[opening]:
        amazons_turn(start, choice)
    values = {}
    for choices in product(range(3), repeat=3):
        board = start.clone()
        for index, choice in enumerate(choices):
            if board.is_terminal():
                break
            amazons_turn(board, choice)
            if index < 2 and not board.is_terminal():
                amazons_turn(board, (opponent + index) % 3)
        score = native_mobility(board)
        values[choices] = -abs(score - 3) if law == 'objective' else score
    low, high = min(values.values()), max(values.values())
    return {key: (score - low) / (high - low) if high > low else 1. for key, score in values.items()}


class NativeAmazons(DelayedChallenge):
    """Use staged native moves to preserve mobility against a hidden opposing style."""

    games, horizon, baseline, ceiling = 5, 147, .238, .988
    rates, scale, offset, modulus = (.99950, .00019, .00019, .00012), 79, 439, 65537
    later = 40

    def initialize(self):
        self.schedule, self.prefix, self.total = {}, {}, 0.
        cursor = 2
        for turn in range(self.games):
            appearance = self.rng.randrange(3 * len(OPENINGS))
            grade = self.rng.uniform(.983, 1.)
            for stage in range(3):
                cursor += self.rng.randrange(2, 7)
                self.schedule[cursor] = turn, appearance, stage, grade
            cursor += self.rng.randrange(2, 6)

    def observe(self, regime, active):
        state = self.schedule.get(self.age)
        if state is None:
            word = 0
        else:
            _, appearance, stage, _ = state
            word = self.later + stage if stage else appearance + 1
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        event = self.schedule.get(self.age)
        if event and command in COMMANDS:
            game, appearance, stage, grade = event
            earlier = self.prefix.get(game, ())
            if len(earlier) == stage:
                chosen = (*earlier, COMMANDS.index(command))
                self.prefix[game] = chosen
                if stage == 2:
                    law = regime if active else 'stationary'
                    self.total += grade * native_scores(appearance, law)[chosen]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / self.games

    @classmethod
    def remember(cls, word, state, command, _law):
        appearance, prefix, earlier = (None, (), 0) if state is None else state
        if earlier and command in COMMANDS:
            prefix = (*prefix, COMMANDS.index(command))
        if 0 < word < cls.later:
            appearance, prefix = word - 1, ()
        return appearance, prefix, word

    @classmethod
    def expert(cls, word, state, law):
        appearance, prefix, _ = state
        if not word or appearance is None or len(prefix) >= 3:
            return KEEP
        scores = native_scores(appearance, law)
        capable = (path for path in scores if path[:len(prefix)] == prefix)
        plan = max(capable, key=scores.__getitem__)
        return COMMANDS[plan[len(prefix)]]


class BuoyancyDepth(DelayedChallenge):
    """Track stochastic depth with delayed ballast commands and sparse density reports."""

    horizon, baseline, ceiling = 129, .229, .979
    rates, scale, offset, modulus = (.99950, .00020, .00020, .00010), 113, 2351, 1_000_003
    pumps, targets = (-.34, .08, .44, 0.), (-.65, -.28, .17, .61)

    def initialize(self):
        self.depth, self.speed, self.density = 0., 0., self.rng.uniform(-.16, .16)
        self.queue, self.total = (3, 3), 0.
        tag = self.rng.randrange(len(self.targets))
        self.environment = []
        for _ in range(self.horizon):
            if self.rng.random() < .13:
                tag = self.rng.randrange(len(self.targets))
            self.environment.append((tag, self.rng.uniform(-.045, .045), self.rng.uniform(-.024, .024),
                                     self.rng.uniform(.984, 1.)))

    @classmethod
    def target(cls, cue, law):
        return cls.targets[(cue + (law == 'objective')) % len(cls.targets)]

    @classmethod
    def step_depth(cls, depth, speed, density, command, law):
        drag = .42 if law == 'dynamics' else .63
        velocity = drag * speed + cls.pumps[command] + density
        return .63 * depth + velocity, velocity

    @classmethod
    def defects(cls, depth, speed, density, queue, cue, law):
        for command in queue:
            depth, speed = cls.step_depth(depth, speed, density, command, law)
        return tuple((cls.step_depth(depth, speed, density, command, law)[0] - cls.target(cue, law))**2
                     for command in range(3))

    def observe(self, regime, active):
        cue, _, _, _ = self.environment[min(self.age, self.horizon-1)]
        depth = max(0, min(40, round(10 * self.depth) + 20))
        speed = max(0, min(24, round(10 * self.speed) + 12))
        density = max(1, min(9, round(20 * self.density) + 5)) if self.age % 5 == 0 else 0
        word = ((((cue * 4 + self.queue[0]) * 4 + self.queue[1]) * 41 + depth) * 25 + speed) * 10 + density
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        tag, wave, drift, grade = self.environment[self.age]
        law = regime if active else 'stationary'
        if command in COMMANDS:
            errors = self.defects(self.depth, self.speed, self.density, self.queue, tag, law)
            regret = errors[COMMANDS.index(command)] - min(errors)
            self.total += grade * max(0., 1. - 2.4 * regret)
        self.depth, self.speed = self.step_depth(self.depth, self.speed, self.density, self.queue[0], law)
        self.depth += wave
        self.density = .97 * self.density + drift
        self.queue = self.queue[1], COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / (self.horizon - 1)

    @classmethod
    def remember(cls, reading, memory, _command, _law):
        marker = reading % 10
        return (marker - 5) / 20 if marker else .97 * (memory or 0.)

    @classmethod
    def expert(cls, reading, density, law):
        packed, _ = divmod(reading, 10)
        packed, speed = divmod(packed, 25)
        packed, depth = divmod(packed, 41)
        packed, recent = divmod(packed, 4)
        cue, earlier = divmod(packed, 4)
        errors = cls.defects((depth - 20) / 10, (speed - 12) / 10, density, (earlier, recent), cue, law)
        return COMMANDS[min(range(3), key=errors.__getitem__)]


TASKS = {FLYWHEEL: FlywheelAlignment, CHARGE: PulseCharging, AMAZONS: NativeAmazons, BUOYANCY: BuoyancyDepth,
         REFUSAL: FlywheelAlignment}


def payout_check():
    if any(TASKS[name].width != PressureProcess.width for name in NOMINATIONS):
        raise ValueError('all task payouts must share the declared envelope scale')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'recipe-excitation-qualification:{family}:{law}'
        with patch.object(prior, 'TASKS', TASKS):
            returns = [prior.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
            witness = prior.payout(family, law, f'{seed}:witness', witness=True)
        yield dict(family=family, law=law, draws=len(returns), graded=sum(0. < value < 1. for value in returns),
                   mean_random_gain=mean(returns), min_gain=min(returns), max_gain=max(returns), witness_gain=witness)

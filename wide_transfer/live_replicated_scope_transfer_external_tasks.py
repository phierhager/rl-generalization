"""Stochastic, hidden-state and irreversible mechanisms for the frozen scope test."""

from functools import cache, lru_cache
from math import exp

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.scope_monitor_tasks import KEEP


SNAP = 'thermoelastic_snapthrough_recovery'
TRACK = 'intermittent_stroboscopic_phase_unwrapping'
SPAN = 'irreversible_sensor_span_selection'
TILES = 'native_2048_stochastic_merge_control'
REFUSAL = 'snapthrough_without_attested_retreat'
NOMINATIONS = {SNAP: 'dynamics', TRACK: 'observation', SPAN: 'objective', TILES: 'actions'}


class Snapthrough(PublicReadout):
    """Damp a heat-dependent elastic element whose low-energy side can switch."""

    horizon, baseline, ceiling = 149, .229, .979
    rates = .99952, .00018, .00020, .00010
    scale, offset, modulus = 109, 2419, 1_000_003
    forces = (-.67, .04, .67)
    targets = (-.70, -.08, .68)
    bins = 21, 13, 7

    def initialize(self):
        self.position = self.rng.uniform(-.42, .42)
        self.velocity = self.rng.uniform(-.17, .17)
        self.heat = self.rng.uniform(.34, .63)
        self.side = int(self.position >= 0.)
        self.credit = 0.
        target = self.rng.randrange(len(self.targets))
        self.inputs = []
        for _ in range(self.horizon):
            if self.rng.random() < .17:
                target = self.rng.randrange(len(self.targets))
            self.inputs.append((target, self.rng.uniform(-.017, .017), self.rng.uniform(.986, 1.)))

    @classmethod
    def transition(cls, p, v, heat, side, force, law):
        drag = .63 if law == 'dynamics' else .78
        spring = (.75 + .27 * heat) * (p - p ** 3)
        memory = (.09 + .05 * heat) * (2 * side - 1)
        velocity = clip(drag * v + .25 * (spring + memory + force), -.55, .55)
        position = clip(p + velocity, -1., 1.)
        barrier = .24 + .22 * heat
        latch = int(position > 0.) if abs(position) > barrier else side
        return position, velocity, clip(.92 * heat + .035 + .055 * force ** 2), latch

    @classmethod
    def costs(cls, position, velocity, heat, side, target, law):
        target = cls.targets[(target + (law == 'objective')) % len(cls.targets)]
        values = []
        for force in cls.forces:
            p, v, h, latch = cls.transition(position, velocity, heat, side, force, law)
            future, _, _, _ = cls.transition(p, v, h, latch, 0., law)
            values.append((future - target) ** 2 + .27 * v ** 2 + .085 * force ** 2)
        return values

    def observe(self, regime, active):
        p, v, h = self.bins
        target = self.inputs[self.age][0]
        code = (target * 2 + self.side) * p + quantize(self.position, p, -1., 1.)
        code = code * v + quantize(self.velocity, v, -.55, .55)
        code = code * h + quantize(self.heat, h)
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        law = regime if active and regime in ('dynamics', 'objective') else 'stationary'
        target, gust, grade = self.inputs[self.age]
        force = 0.
        if command in COMMANDS:
            index = COMMANDS.index(command)
            costs = self.costs(self.position, self.velocity, self.heat, self.side, target, law)
            self.credit += grade * exp(-1.7 * (costs[index] - min(costs)))
            force = self.forces[index]
        p, v, self.heat, self.side = self.transition(self.position, self.velocity, self.heat, self.side, force, law)
        self.position, self.velocity = clip(p + gust, -1., 1.), v
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _memory, law):
        p, v, h = cls.bins
        code, heat = divmod(reading, h)
        code, velocity = divmod(code, v)
        code, position = divmod(code, p)
        target, side = divmod(code, 2)
        values = cls.costs(2. * position / (p - 1) - 1., 1.1 * velocity / (v - 1) - .55,
                           heat / (h - 1), side, target, law)
        return COMMANDS[min(range(len(values)), key=values.__getitem__)]


class PhaseUnwrapping(PublicReadout):
    """Track a hidden rotating phase between sporadic public absolute readings."""

    horizon, baseline, ceiling = 131, .232, .982
    rates = .99950, .00021, .00018, .00011
    scale, offset, modulus = 97, 811, 65537
    size, sentinel = 15, 15
    shifts = (-3, 0, 3)

    def initialize(self):
        self.phase, self.credit = self.rng.randrange(self.size), 0.
        self.inputs = []
        goal = self.rng.randrange(self.size)
        for age in range(self.horizon):
            if self.rng.random() < .21:
                goal = self.rng.randrange(self.size)
            tick = self.rng.choice((-2, -1, 1, 2))
            reveal = not age or self.rng.random() < .28
            self.inputs.append((goal, tick, reveal, self.rng.uniform(.982, 1.)))

    @classmethod
    def advance(cls, phase, tick, command, law):
        shift = cls.shifts[COMMANDS.index(command)] if command in COMMANDS else 0
        return (phase + tick + shift * (2 if law == 'dynamics' else 1)) % cls.size

    @classmethod
    def distance(cls, phase, target):
        distance = (phase - target) % cls.size
        return min(distance, cls.size - distance)

    def observe(self, regime, active):
        goal, tick, reveal, _ = self.inputs[self.age]
        pulse = self.phase if reveal else self.sentinel
        return self.coded(((goal * 5 + tick + 2) * (self.size + 1)) + pulse, regime, active)

    def update(self, command, regime, active):
        law = regime if active and regime in ('dynamics', 'objective') else 'stationary'
        target, tick, _, grade = self.inputs[self.age]
        if law == 'objective':
            target = (target + 4) % self.size
        if command in COMMANDS:
            best = min(self.distance(self.advance(self.phase, tick, option, law), target) for option in COMMANDS)
            cost = self.distance(self.advance(self.phase, tick, command, law), target)
            self.credit += grade * exp(-.48 * (cost - best))
        self.phase = self.advance(self.phase, tick, command, law)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def remember(cls, code, previous, command, law):
        packed, pulse = divmod(code, cls.size + 1)
        _, tick = divmod(packed, 5)
        if pulse != cls.sentinel:
            return pulse, tick - 2
        phase, prior_tick = previous
        return cls.advance(phase, prior_tick, command, law), tick - 2

    @classmethod
    def expert(cls, code, state, law):
        phase, tick = state
        target = (code // (cls.size + 1) // 5 + (4 if law == 'objective' else 0)) % cls.size
        return min(COMMANDS, key=lambda action: cls.distance(cls.advance(phase, tick, action, law), target))


@cache
def span_with(span, vector):
    return tuple(sorted(set(span) | {word ^ vector for word in span}))


def span_key(span):
    return sum(1 << vector for vector in span)


def unpack_span(key):
    return tuple(vector for vector in range(16) if key & (1 << vector))


@cache
def probes(profile, stage, law):
    offsets = (1 + profile, 6 + 2 * profile, 10 + profile)
    step = 4 if law == 'dynamics' else 3
    return tuple((offset + step * stage + index) % 15 + 1 for index, offset in enumerate(offsets))


def span_payoff(span, profile, law):
    # Coordinate vectors model independently recoverable diagnostic signals.
    target = (1, 2, 4, 8) if law != 'objective' else (3, 5, 9, 14)
    weights = tuple(1 + (axis + profile) % 4 for axis in range(len(target)))
    return sum(weight for word, weight in zip(target, weights, strict=True) if word in span)


@cache
def best_span(span, profile, stage, law):
    if stage == 4:
        return span_payoff(span, profile, law)
    return max(best_span(span_with(span, vector), profile, stage + 1, law)
               for vector in (*probes(profile, stage, law), 0))


class SensorSpan(PublicReadout):
    """Commit to sensor combinations whose joint span determines terminal coverage."""

    horizon, baseline, ceiling = 137, .236, .986
    rates = .99949, .00019, .00021, .00011
    scale, offset, modulus = 149, 137, 16_777_213
    count = 5

    def initialize(self):
        self.schedule, self.states, self.profiles, self.quality_factors = {}, [], [], []
        clock = 4
        for lot in range(self.count):
            self.profiles.append(self.rng.randrange(5))
            self.states.append((0,))
            self.quality_factors.append(self.rng.uniform(.986, 1.))
            for stage in range(4):
                clock += self.rng.randrange(3, 6)
                self.schedule[clock] = lot, stage
            clock += self.rng.randrange(2, 6)

    def observe(self, regime, active):
        event = self.schedule.get(self.age)
        code = 0
        if event is not None:
            lot, stage = event
            code = 1 + ((self.profiles[lot] * 4 + stage) << 16) + span_key(self.states[lot])
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        event = self.schedule.get(self.age)
        if event is not None and command in COMMANDS:
            lot, stage = event
            law = regime if active and regime == 'dynamics' else 'stationary'
            vector = probes(self.profiles[lot], stage, law)[COMMANDS.index(command)]
            self.states[lot] = span_with(self.states[lot], vector)
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active and regime in ('dynamics', 'objective') else 'stationary'
        return sum(grade * span_payoff(span, profile, law) / best_span((0,), profile, 0, law)
                   for profile, span, grade in zip(self.profiles, self.states, self.quality_factors, strict=True)) / self.count

    @classmethod
    def expert(cls, reading, _memory, law):
        if not reading:
            return KEEP
        profile_stage, key = divmod(reading - 1, 1 << 16)
        profile, stage = divmod(profile_stage, 4)
        span = unpack_span(key)
        values = [best_span(span_with(span, vector), profile, stage + 1, law)
                  for vector in probes(profile, stage, law)]
        return COMMANDS[max(range(len(values)), key=values.__getitem__)]


@cache
def tile_game():
    import pyspiel

    return pyspiel.load_game('2048')


def spawn(chance, uniform, law):
    outcomes = chance.chance_outcomes()
    if law == 'dynamics':
        cells = len(outcomes) / 2
        outcomes = [(action, (.65 if action % 2 == 0 else .35) / cells) for action, _ in outcomes]
    selected = outcomes[-1][0]
    for action, probability in outcomes:
        uniform -= probability
        if uniform <= 0.:
            return action
    return selected


def read_tiles(code):
    turns = []
    while code >= 1 << 11:
        code, tail = divmod(code, 128)
        turns.append(divmod(tail, 32))
    state = tile_game().new_initial_state().child((code >> 5) & 31).child(code & 31)
    for action, event in reversed(turns):
        state = state.child(action).child(event)
    return state


@lru_cache(maxsize=16384)
def tile_options(code, law):
    state = read_tiles(code)
    legal = state.legal_actions()
    choices = tuple(legal[index % len(legal)] for index in range(len(COMMANDS)))
    values = []
    for move in choices:
        after = state.child(move)
        board = tuple(map(int, str(after).split()))
        anchor = board[3] if law == 'objective' else board[12]
        values.append(after.rewards()[0] + .22 * anchor + .18 * board.count(0))
    return choices, tuple(values)


class NativeTileMerge(PublicReadout):
    """Control a native 2048 board with stochastic arrivals and irregular command opportunities."""

    horizon, baseline, ceiling = 127, .238, .988
    rates = .99953, .00018, .00018, .00011
    scale, offset, modulus = 181, 2203, 2 ** 61 - 1
    games, turns = 3, 6

    def initialize(self):
        self.events, self.codes, self.credit = {}, [], 0.
        clock = 4
        for group in range(self.games):
            root = tile_game().new_initial_state()
            first = spawn(root, self.rng.random(), 'stationary')
            second = spawn(root.child(first), self.rng.random(), 'stationary')
            self.codes.append((1 << 10) + 32 * first + second)
            for _ in range(self.turns):
                clock += self.rng.randrange(3, 6)
                self.events[clock] = group, self.rng.random(), self.rng.uniform(.984, 1.)
            clock += self.rng.randrange(2, 5)

    def observe(self, regime, active):
        event = self.events.get(self.age)
        return self.coded(self.codes[event[0]] if event else 0, regime, active)

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event is not None:
            group, uniform, grade = event
            law = regime if active and regime in ('dynamics', 'objective') else 'stationary'
            code = self.codes[group]
            choices, values = tile_options(code, law)
            index = COMMANDS.index(command) if command in COMMANDS else 0
            if command in COMMANDS:
                self.credit += grade * exp(-.3 * (max(values) - values[index]))
            action = choices[index]
            chance = read_tiles(code).child(action)
            event = spawn(chance, uniform, law)
            self.codes[group] = code * 128 + action * 32 + event
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.games * self.turns)

    @classmethod
    def expert(cls, reading, _memory, law):
        if not reading:
            return KEEP
        _, values = tile_options(reading, law)
        return COMMANDS[max(range(len(values)), key=values.__getitem__)]


TASKS = {SNAP: Snapthrough, TRACK: PhaseUnwrapping, SPAN: SensorSpan, TILES: NativeTileMerge, REFUSAL: Snapthrough}

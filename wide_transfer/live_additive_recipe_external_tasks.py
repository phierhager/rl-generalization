"""Qualitative external tests selected after the hosted live recipe seal."""

from functools import cache
from itertools import permutations, product
from math import exp, tanh
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as previous
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


CONVEYOR = 'continuous_stochastic_conveyor_spacing_control'
BIDS = 'native_goofspiel_hidden_bid_planning'
FILTER = 'irreversible_multiplicative_filter_lamination'
BALANCE = 'irreversible_counterweight_load_balancing'
REFUSAL = 'filter_lamination_without_verified_retreat'
NOMINATIONS = {CONVEYOR: 'dynamics', BIDS: 'actions', FILTER: 'observation', BALANCE: 'objective'}
COMMANDS = SECURE, FAST, REVERSE


class ConveyorSpacing(DelayedChallenge):
    """Control a delayed, load-dependent conveyor with a continuously varying gap."""

    horizon, baseline, ceiling = 131, 0.226, 0.976
    rates, scale, offset, modulus = (0.99949, 0.00020, 0.00020, 0.00011), 139, 739, 1000003
    signals, throttle = (0.25, 0.49, 0.68, 0.83), (-0.12, 0.10, 0.27, 0.0)

    def initialize(self):
        self.gap, self.velocity = self.rng.uniform(0.2, 0.8), 0.0
        self.load, self.pending, self.total = 0.0, (3, 3), 0.0
        self.stream = []
        target = self.rng.randrange(len(self.signals))
        for _ in range(self.horizon):
            if self.rng.random() < 0.22:
                target = self.rng.randrange(len(self.signals))
            self.stream.append((target, self.rng.uniform(-0.14, 0.14), self.rng.uniform(0.982, 1.0)))

    def reading(self):
        tag, _, _ = self.stream[self.age]
        gap = max(0, min(10, round(10 * self.gap)))
        speed = max(0, min(10, round(5 * self.velocity) + 5))
        old, recent = self.pending
        return ((tag * 4 + old) * 4 + recent) * 121 + gap * 11 + speed

    def observe(self, regime, active):
        return self.coded(self.reading(), regime, active)

    @classmethod
    def defects(cls, reading, law):
        packet, detail = divmod(reading, 121)
        gap, speed = divmod(detail, 11)
        packet, recent = divmod(packet, 4)
        tag, old = divmod(packet, 4)
        preferred = cls.signals[(tag + 1) % len(cls.signals) if law == 'objective' else tag]
        friction, delay = (0.38, 0.18) if law == 'dynamics' else (0.53, 0.10)
        forecast = gap / 10 + friction * (speed - 5) / 5 - delay * (cls.throttle[old] + cls.throttle[recent])
        return tuple((forecast - 0.67 * command - preferred)**2 for command in cls.throttle[:3])

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        _, shift, quality = self.stream[self.age]
        if command in COMMANDS:
            defects = self.defects(self.reading(), law)
            self.total += quality * exp(-18.0 * (defects[COMMANDS.index(command)] - min(defects)))
        old, recent = self.pending
        self.load = 0.81 * self.load + shift
        response, drag = (0.80, 0.56) if law == 'dynamics' else (0.58, 0.72)
        self.velocity = tanh(drag * self.velocity - response * self.throttle[old] + self.load
                             + 0.45 * (0.48 - self.gap) * abs(0.48 - self.gap))
        self.gap = max(0.03, min(0.97, self.gap + 0.19 * self.velocity))
        self.pending = recent, COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _state, law):
        errors = cls.defects(reading, law)
        return COMMANDS[min(range(3), key=errors.__getitem__)]


@cache
def goofspiel():
    import pyspiel

    return pyspiel.load_game('goofspiel(players=2,num_cards=5,imp_info=true,points_order=descending,returns_type=point_difference)')


def bid(state, rank):
    legal = state.legal_actions(0)
    return legal[rank * (len(legal) - 1) // 2]


@cache
def bid_options(opponent, law):
    outcomes = []
    preferences = opponent[::-1] if law == 'dynamics' else opponent
    for first, second in product(range(3), repeat=2):
        state = goofspiel().new_initial_state()
        for turn, preference in enumerate(preferences):
            if state.is_terminal():
                break
            rank = (first, second)[turn] if turn < 2 else (2 if turn % 2 == 0 else 0)
            state.apply_actions([bid(state, rank), preference])
        if not state.is_terminal():
            raise ValueError('a native bid sequence must reach the outcome')
        points = state.returns()[0]
        outcomes.append(-abs(points - 1.0) if law == 'objective' else points)
    low, high = min(outcomes), max(outcomes)
    return tuple((score - low) / (high - low) if high > low else 1.0 for score in outcomes)


@cache
def bid_profiles():
    return tuple(p for p in permutations(range(5))
                 if all(len(set(bid_options(p, law))) >= 3 for law in ('stationary', 'dynamics', 'objective')))


class HiddenBid(DelayedChallenge):
    """Retain a public opponent cue through sequential hidden native bids."""

    games, horizon, baseline, ceiling = 7, 133, 0.233, 0.983
    rates, scale, offset, modulus = (0.99950, 0.00021, 0.00018, 0.00011), 113, 1309, 65537
    commit = 200

    def initialize(self):
        self.entries, self.first, self.total = {}, {}, 0.0
        cursor = 2
        for game in range(self.games):
            profile = self.rng.randrange(len(bid_profiles()))
            grade = self.rng.uniform(0.980, 1.0)
            cursor += self.rng.randrange(1, 5)
            self.entries[cursor] = game, profile, grade, False
            cursor += self.rng.randrange(3, 8)
            self.entries[cursor] = game, profile, grade, True
            cursor += self.rng.randrange(2, 5)

    def observe(self, regime, active):
        entry = self.entries.get(self.age)
        word = (self.commit if entry[3] else entry[1] + 1) if entry else 0
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        entry = self.entries.get(self.age)
        if entry is not None and command in COMMANDS:
            game, profile, grade, final = entry
            choice = COMMANDS.index(command)
            if not final:
                self.first[game] = choice
            elif game in self.first:
                law = regime if active else 'stationary'
                self.total += grade * bid_options(bid_profiles()[profile], law)[3 * self.first[game] + choice]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / self.games

    @classmethod
    def remember(cls, word, state, previous, _law):
        profile, chosen, earlier = (None, None, 0) if state is None else state
        if 0 < earlier < cls.commit and previous in COMMANDS:
            chosen = COMMANDS.index(previous)
        if 0 < word < cls.commit:
            profile, chosen = word - 1, None
        return profile, chosen, word

    @classmethod
    def expert(cls, word, state, law):
        profile, chosen, _ = state
        if word == 0 or profile is None:
            return KEEP
        payoffs = bid_options(bid_profiles()[profile], law)
        if word == cls.commit:
            if chosen is None:
                return KEEP
            return COMMANDS[max(range(3), key=lambda idx: payoffs[3 * chosen + idx])]
        return COMMANDS[max(range(9), key=payoffs.__getitem__) // 3]


def accumulated(counts, effects):
    return tuple(sum(count * value for count, value in zip(counts, coord, strict=True))
                 for coord in zip(*effects, strict=True))


@cache
def count_table(width, effects):
    solutions = {accumulated(counts, effects): counts for counts in product(range(width + 1), repeat=3)
                 if sum(counts) <= width}
    expected = (width + 1) * (width + 2) * (width + 3) // 6
    if len(solutions) != expected:
        raise ValueError('the public witness needs complete local control information')
    return solutions


class IrreversibleLots(DelayedChallenge):
    precision, surfaces, strokes = 0, 0, 0
    additive, edited = (), ()

    def initialize(self):
        self.schedule = {}
        self.depth = self.clear()
        self.amount, self.complete = 0.0, 0
        cursor = 2
        for _ in range(self.surfaces):
            draws = [self.rng.randrange(3) for _ in range(self.strokes)]
            order = tuple(draws.count(index) for index in range(3))
            grade = self.rng.uniform(0.983, 1.0)
            for turn in range(self.strokes):
                cursor += self.rng.randrange(1, 5)
                self.schedule[cursor] = order, turn, grade
            cursor += self.rng.randrange(2, 6)

    def observe(self, regime, active):
        word = 0
        if self.age in self.schedule:
            order, turn, _ = self.schedule[self.age]
            depth = (0, 0, 0) if turn == 0 else self.read_depth()
            word = 1
            for digit in (*order[:2], *depth):
                word = self.precision * word + digit
        return self.coded(word, regime, active)

    @classmethod
    def effects(cls, law):
        return cls.edited if law == 'dynamics' else cls.additive

    @staticmethod
    def target(order, law):
        return (order[2], order[0], order[1]) if law == 'objective' else order

    def update(self, command, regime, active):
        entry = self.schedule.get(self.age)
        if entry is not None:
            order, turn, grade = entry
            if turn == 0:
                self.depth = self.clear()
            law = regime if active else 'stationary'
            effects = self.effects(law)
            if command in COMMANDS:
                self.move(effects[COMMANDS.index(command)])
            if turn == self.strokes - 1 and self.read_depth() == accumulated(self.target(order, law), effects):
                self.complete += 1
                self.amount += grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.amount / self.surfaces if self.complete >= self.surfaces - 1 else 0.0

    @classmethod
    def expert(cls, word, _state, law):
        if word == 0:
            return KEEP
        digits = []
        for _ in range(5):
            word, digit = divmod(word, cls.precision)
            digits.append(digit)
        first, second, x, y, z = reversed(digits)
        goal = cls.target((first, second, cls.strokes - first - second), law)
        current = count_table(cls.strokes, cls.effects(law)).get((x, y, z))
        if current is None:
            return KEEP
        return next((action for index, action in enumerate(COMMANDS) if current[index] < goal[index]), KEEP)


class FilterLamination(IrreversibleLots):
    """Laminate irreversible optical layers with multiplicative transmission."""

    precision, surfaces, strokes = 11, 7, 3
    horizon, baseline, ceiling = 145, 0.235, 0.985
    rates, scale, offset, modulus = (0.99950, 0.00018, 0.00020, 0.00012), 163, 271, 262147
    additive, edited = ((1, 2, 0), (2, 0, 1), (0, 1, 2)), ((2, 1, 0), (1, 0, 3), (0, 2, 1))

    @staticmethod
    def clear():
        return 1, 1, 1

    def move(self, effect):
        self.depth = tuple(value * (2 ** attenuation) for value, attenuation in zip(self.depth, effect, strict=True))

    def read_depth(self):
        return tuple(value.bit_length() - 1 for value in self.depth)


class CounterweightLots(IrreversibleLots):
    """Place packages irrevocably to match load and two balance moments."""

    precision, surfaces, strokes = 17, 5, 5
    horizon, baseline, ceiling = 153, 0.240, 0.990
    rates, scale, offset, modulus = (0.99950, 0.00020, 0.00020, 0.00010), 149, 811, 4000037
    additive, edited = ((2, 1, 0), (1, 0, 2), (3, 2, 1)), ((2, 0, 1), (1, 2, 0), (3, 1, 2))

    @staticmethod
    def clear():
        return 0, 0, 0

    def move(self, effect):
        self.depth = tuple(value + placed for value, placed in zip(self.depth, effect, strict=True))

    def read_depth(self):
        return self.depth


TASKS = {CONVEYOR: ConveyorSpacing, BIDS: HiddenBid, FILTER: FilterLamination, BALANCE: CounterweightLots,
         REFUSAL: FilterLamination}


def payout_check(_design):
    if any(TASKS[family].width != PressureProcess.width for family in NOMINATIONS):
        raise ValueError('task mechanics must preserve the certified payout scale')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'checked-recipe-transfer-qualification:{family}:{law}'
        with patch.object(previous, 'TASKS', TASKS):
            values = [previous.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
            witness = previous.payout(family, law, f'{seed}:delayed-witness', witness=True)
        yield dict(family=family, law=law, draws=len(values), graded=sum(0.0 < value < 1.0 for value in values),
                   mean_random_gain=mean(values), min_gain=min(values), max_gain=max(values), delayed_witness_gain=witness)

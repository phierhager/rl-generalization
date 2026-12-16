"""Fresh continuous feedback, streaming compression, and native contract decisions."""

from functools import cache
from itertools import product
from math import exp, tanh
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as payout_fixture
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


FROST = 'stochastic_freeze_thaw_defrost_regulation'
DELTA = 'latent_delta_sigma_noise_shaping'
DICTIONARY = 'irreversible_adaptive_dictionary_compression'
OH_HELL = 'native_oh_hell_exact_trick_contract'
REFUSAL = 'freeze_thaw_without_verified_retreat'
NOMINATIONS = {FROST: 'dynamics', DELTA: 'observation', DICTIONARY: 'objective', OH_HELL: 'actions'}
COMMANDS = SECURE, FAST, REVERSE


def bound(value, lower, upper):
    return max(lower, min(upper, value))


class FrostRegulation(DelayedChallenge):
    """Pulsed heating trades deposited film against coil temperature and current demand."""

    horizon, baseline, ceiling = 137, .232, .982
    rates, scale, offset, modulus = (.99950, .00020, .00019, .00011), 73, 1109, 1_000_003
    heating = -.56, .02, .62, 0.
    target = -.53, .0, .52
    resolution = 17

    def initialize(self):
        self.coil = self.rng.uniform(-.39, .26)
        self.film = self.rng.uniform(.10, .40)
        self.humidity = self.rng.uniform(.20, .65)
        self.queued, self.total = 3, 0.
        demand = self.rng.randrange(3)
        self.loads = []
        for _ in range(self.horizon):
            if self.rng.random() < .16:
                demand = self.rng.randrange(3)
            self.loads.append((demand, self.rng.uniform(-.035, .035), self.rng.uniform(-.045, .045),
                               self.rng.uniform(.985, 1.)))

    @classmethod
    def next_coil(cls, coil, film, command, law):
        retention, exchange = (.81, .44) if law == 'dynamics' else (.64, .23)
        return tanh(retention * coil + cls.heating[command] * (1. - exchange * film))

    @classmethod
    def defects(cls, coil, film, queued, demand, law):
        target = cls.target[(demand + (law == 'objective')) % len(cls.target)]
        carry = cls.next_coil(coil, film, queued, law)
        goal = target + .18 * film
        return tuple((cls.next_coil(carry, film, command, law) - goal)**2 + .06 * cls.heating[command]**2
                     for command in range(len(COMMANDS)))

    def observe(self, regime, active):
        demand, _, _, _ = self.loads[self.age]
        thermal = bound(round(8 * self.coil) + 8, 0, 16)
        deposit = bound(round(16 * self.film), 0, 16)
        word = (((demand * 4 + self.queued) * self.resolution + thermal) * self.resolution + deposit)
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        demand, gust, humidity, grade = self.loads[self.age]
        law = regime if active else 'stationary'
        if command in COMMANDS:
            scores = self.defects(self.coil, self.film, self.queued, demand, law)
            self.total += grade * exp(-5.2 * (scores[COMMANDS.index(command)] - min(scores)))
        self.coil = bound(self.next_coil(self.coil, self.film, self.queued, law) + gust, -1., 1.)
        self.humidity = bound(.97 * self.humidity + .03 * .48 + humidity, .04, .94)
        freeze = self.humidity * max(0., -.16 - self.coil)
        thaw = max(0., self.coil - .12) * (1. if law == 'dynamics' else .67)
        self.film = bound(self.film * (1. - .23 * thaw) + .11 * freeze, 0., 1.)
        self.queued = COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _memory, law):
        prefix, deposit = divmod(reading, cls.resolution)
        prefix, thermal = divmod(prefix, cls.resolution)
        demand, queued = divmod(prefix, 4)
        ranks = cls.defects((thermal - 8) / 8, deposit / 16, queued, demand, law)
        return COMMANDS[min(range(len(COMMANDS)), key=ranks.__getitem__)]


class DeltaSigma(DelayedChallenge):
    """Limit delayed quantization error using a partially observed pair of integrators."""

    horizon, baseline, ceiling = 141, .237, .987
    resolution = 15
    stride = resolution**2
    rates, scale, offset, modulus = (.99949, .00019, .00021, .00011), 1, 17 * 4 * stride, 1_000_003
    levels = -.61, .0, .61, 0.
    inputs = -.22, -.08, .08, .22

    def initialize(self):
        self.current, self.accumulated = self.rng.uniform(-.21, .21), 0.
        self.hidden = self.rng.uniform(-.04, .04)
        self.queued, self.total = 3, 0.
        tag = self.rng.randrange(len(self.inputs))
        self.wave = []
        for _ in range(self.horizon):
            if self.rng.random() < .16:
                tag = self.rng.randrange(len(self.inputs))
            self.wave.append((tag, self.rng.uniform(-.016, .016), self.rng.uniform(.986, 1.)))

    @classmethod
    def response(cls, current, accumulated, queued, tag, law):
        forcing = cls.inputs[(tag + (2 if law == 'objective' else 0)) % len(cls.inputs)]
        carry = .77 * current + .34 * accumulated + forcing - cls.levels[queued]
        filtered = (.79 if law == 'dynamics' else .58) * carry + .43 * accumulated
        return tuple((filtered + forcing - cls.levels[command])**2 + .024 * (cls.levels[command] - cls.levels[queued])**2
                     for command in range(len(COMMANDS)))

    def observe(self, regime, active):
        tag, _, _ = self.wave[self.age]
        fast = bound(round(5 * self.current) + 7, 0, 14)
        slow = bound(round(7 * self.accumulated) + 7, 0, 14)
        blank = self.age % 5 != 0
        if blank:
            slow = 7
        elif regime == 'observation' and active:
            fast, slow = slow, fast
        group = 2 * tag + int(blank)
        word = ((4 * group + self.queued) * self.resolution + fast) * self.resolution + slow
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        tag, drift, grade = self.wave[self.age]
        law = regime if active else 'stationary'
        if command in COMMANDS:
            errors = self.response(self.current, self.accumulated, self.queued, tag, law)
            self.total += grade * exp(-2.6 * (errors[COMMANDS.index(command)] - min(errors)))
        self.hidden = .83 * self.hidden + drift
        self.current = tanh((.79 if law == 'dynamics' else .63) * self.current + self.inputs[tag]
                            - self.levels[self.queued] + self.hidden)
        self.accumulated = tanh(.70 * self.accumulated + .13 * self.current)
        self.queued = COMMANDS.index(command) if command in COMMANDS else 3
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / (self.horizon - 1)

    @classmethod
    def decoded(cls, word, law):
        word, slow = divmod(word, cls.resolution)
        word, fast = divmod(word, cls.resolution)
        group, command = divmod(word, 4)
        tag, blank = divmod(group, 2)
        if law == 'observation' and not blank:
            fast, slow = slow, fast
        return tag, blank, command, (fast - 7) / 5, (slow - 7) / 7

    @classmethod
    def remember(cls, word, memory, _last, law):
        _, blank, _, current, accumulated = cls.decoded(word, law)
        return tanh(.70 * (memory or 0.) + .13 * current) if blank else accumulated

    @classmethod
    def expert(cls, reading, memory, law):
        tag, _, queued, current, _ = cls.decoded(reading, law)
        errors = cls.response(current, memory, queued, tag, law)
        return COMMANDS[min(range(len(COMMANDS)), key=errors.__getitem__)]


PROGRAMS = tuple(product(range(len(COMMANDS)), repeat=4))


class ScheduledCommitments(DelayedChallenge):
    """Execute four irrevocable decisions at irregular times before a terminal return."""

    slots, horizon = 6, 151
    profile_count, late_marker = 16, 64

    def initialize(self):
        self.schedule, self.programs, self.total = {}, {}, 0.
        cursor = 3
        for lot in range(self.slots):
            profile = self.rng.randrange(self.profile_count)
            grade = self.rng.uniform(.984, 1.)
            for stage in range(4):
                cursor += self.rng.randrange(2, 5)
                self.schedule[cursor] = lot, profile, stage, grade
            cursor += self.rng.randrange(2, 7)

    def reading(self):
        event = self.schedule.get(self.age)
        if event is None:
            return 0
        _, profile, stage, _ = event
        return self.late_marker + stage if stage else 1 + profile

    def observe(self, regime, active):
        return self.coded(self.reading(), regime, active)

    def update(self, command, regime, active):
        event = self.schedule.get(self.age)
        if event is not None and command in COMMANDS:
            lot, profile, stage, grade = event
            prior = self.programs.get(lot, ())
            if len(prior) == stage:
                selected = (*prior, COMMANDS.index(command))
                self.programs[lot] = selected
                if stage == 3:
                    self.total += grade * self.payouts(profile, regime if active else 'stationary')[selected]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / self.slots

    @classmethod
    def remember(cls, readout, memory, command, _law):
        profile, marks, previous = (None, (), 0) if memory is None else memory
        if previous and command in COMMANDS:
            marks = (*marks, COMMANDS.index(command))
        if 0 < readout < cls.late_marker:
            profile, marks = readout - 1, ()
        return profile, marks, readout

    @classmethod
    def expert(cls, readout, memory, law):
        profile, marks, _ = memory
        if not readout or profile is None or len(marks) == 4:
            return KEEP
        scores = cls.payouts(profile, law)
        best = max((program for program in PROGRAMS if program[:len(marks)] == marks), key=scores.__getitem__)
        return COMMANDS[best[len(marks)]]


def normalized(values):
    low, high = min(values.values()), max(values.values())
    return {program: (value - low) / (high - low) if high > low else 1. for program, value in values.items()}


@cache
def dictionary_symbols(profile):
    rng = Random(f'dictionary-public-profile:{profile}')
    popular = rng.randrange(4)
    return (rng.randrange(4), popular, rng.choice((popular, rng.randrange(4))), popular)


def emitted_length(symbols, moves, law):
    table, bits, peak = list(range(4)), 0, 0
    for symbol, move in zip(symbols, moves, strict=True):
        rank = table.index(symbol)
        if law == 'dynamics':
            word_length = (1, 3, 4, 7)[rank]
        else:
            word_length = (1, 3, 5, 8)[rank]
        if move < 2:
            table.pop(rank)
            table.insert(move, symbol)
            word_length += (2, 1)[move]
        bits += word_length
        peak = max(peak, word_length)
    return bits + 3 * peak if law == 'objective' else bits


class DictionaryCompression(ScheduledCommitments):
    """Commit irreversible prefix lengths and update a shared move-to-front dictionary."""

    baseline, ceiling = .228, .978
    rates, scale, offset, modulus = (.99950, .00018, .00021, .00011), 37, 281, 65_537

    @staticmethod
    @cache
    def payouts(profile, law):
        symbols = dictionary_symbols(profile)
        cost = {moves: emitted_length(symbols, moves, law) for moves in PROGRAMS}
        best = min(cost.values())
        return {moves: max(0., 1. - (length - best) / 2.5) for moves, length in cost.items()}


@cache
def oh_hell():
    import pyspiel

    return pyspiel.load_game('oh_hell', {'players': 3, 'num_tricks_fixed': 3, 'num_cards_per_suit': 6,
                                       'num_suits': 4, 'off_bid_penalty': True})


def opponent_turns(state, profile, law):
    while not state.is_terminal() and state.current_player() != 0:
        legal = state.legal_actions()
        selector = (profile + state.current_player() + int(law == 'dynamics')) % 3
        state.apply_action(legal[selector * (len(legal) - 1) // 2])


@cache
def dealt_hand(profile, law):
    rng = Random(f'oh-hell-public-deal:{profile}')
    state = oh_hell().new_initial_state()
    while state.is_chance_node():
        state.apply_action(rng.choice(state.legal_actions()))
    opponent_turns(state, profile, law)
    return state


def contract_value(initial, profile, law, program):
    state = initial.clone()
    for action in program:
        if state.is_terminal():
            break
        legal = state.legal_actions()
        state.apply_action(legal[action * (len(legal) - 1) // 2])
        opponent_turns(state, profile, law)
    if not state.is_terminal():
        raise ValueError('three native tricks and one bid must complete the scoring contract')
    values = state.returns()
    return values[0] - max(values[1:]) if law == 'objective' else values[0]


class NativeOhHell(ScheduledCommitments):
    """Commit native exact-bid trick-taking decisions on a public deal catalogue."""

    baseline, ceiling = .239, .989
    rates, scale, offset, modulus = (.99948, .00020, .00020, .00012), 53, 919, 65_537

    @staticmethod
    @cache
    def payouts(profile, law):
        initial = dealt_hand(profile, law)
        return normalized({program: contract_value(initial, profile, law, program) for program in PROGRAMS})


TASKS = {FROST: FrostRegulation, DELTA: DeltaSigma, DICTIONARY: DictionaryCompression, OH_HELL: NativeOhHell,
         REFUSAL: FrostRegulation}


def payout_check():
    if any(TASKS[name].width != PressureProcess.width for name in NOMINATIONS):
        raise ValueError('all task payouts must share the declared envelope scale')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'ordinary-readout-qualification:{family}:{law}'
        with patch.object(payout_fixture, 'TASKS', TASKS):
            returns = [payout_fixture.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(returns), positive=sum(value > 0. for value in returns),
                   graded=sum(0. < value < 1. for value in returns), mean_random_gain=mean(returns),
                   min_gain=min(returns), max_gain=max(returns))

"""Four first-assessment mechanisms for checked motion and reply learning."""

from functools import lru_cache
from itertools import product
from math import cos, sin
from random import Random

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


TRADES, VORTEX, MAILBOX, CODE, REFUSAL = (
    'native_colored_trails_settlement', 'rotating_flow_transfer', 'preemptive_reply_mailbox',
    'irreversible_prefix_length_assignment', 'preemptive_mailbox_unprotected',
)
NOMINATIONS = {TRADES: 'objective', VORTEX: 'dynamics', MAILBOX: 'observation', CODE: 'actions'}


@lru_cache(maxsize=1)
def colored_trails():
    import pyspiel

    return pyspiel.load_game('colored_trails')


def offered_trade(board, first, second):
    state = colored_trails().new_initial_state().child(board)
    state.apply_action_with_legality_check(first)
    state.apply_action_with_legality_check(second)
    return state


def trade_values(state, social):
    outcomes = tuple(state.child(command).returns() for command in state.legal_actions())
    return tuple(sum(result) if social else result[2] for result in outcomes)


@lru_cache(maxsize=1)
def trade_catalogue():
    random = Random('disclosed-native-terminal-payoffs')
    available = colored_trails().new_initial_state().legal_actions()
    catalogue = set()
    for board in available:
        original = colored_trails().new_initial_state().child(board)
        for _ in range(160):
            first = random.choice(original.legal_actions())
            proposal = original.child(first)
            second = random.choice(proposal.legal_actions())
            state = proposal.child(second)
            private, social = trade_values(state, False), trade_values(state, True)
            best = private.index(max(private)), social.index(max(social))
            if best[0] != best[1] and all(values.index(max(values)) < 2 and values.count(max(values)) == 1
                                          for values in (private, social)):
                catalogue.add((board, first, second))
    if len(catalogue) < 64:
        raise ValueError('the native proposal catalogue needs conflicting receiver and collective preferences')
    return tuple(sorted(catalogue))


class TradeSettlement(DelayedChallenge):
    """Settle one native trade after two delayed proposals from competing suppliers."""

    horizon, baseline, ceiling = 117, .222, .972
    rates, scale, offset, modulus = (.99953, .00019, .00018, .00010), 61, 163, 2_147_483_647
    BOARD, FIRST, SECOND, ANONYMOUS, DECIDE, WAIT, LOCKED = 16, 32, 100032, 200032, 300032, 300033, 300034

    def initialize(self):
        self.starts = (0, *(29 * stage + self.rng.randint(-2, 2) for stage in range(1, 4)))
        self.deals = tuple(self.rng.choice(trade_catalogue()) for _ in self.starts)
        self.values = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.delays = tuple((self.rng.randint(4, 7), self.rng.randint(9, 12)) for _ in self.starts)
        self.credit, self.closed, self.grade = 0, False, self.rng.uniform(.987, 1.)
        self.stage = 0

    def observe(self, regime, active):
        if self.age in self.starts:
            word = 1 + self.values[self.starts.index(self.age)]
        elif self.closed:
            word = self.LOCKED
        else:
            age = self.age - self.starts[self.stage]
            board, first, second = self.deals[self.stage]
            lead, trail = self.delays[self.stage]
            reverse = regime == 'dynamics' and active
            a, b = (second, first) if reverse else (first, second)
            front, after = (self.SECOND, self.FIRST) if reverse else (self.FIRST, self.SECOND)
            if age == 1:
                word = self.BOARD + board
            elif age == lead:
                word = (self.ANONYMOUS if regime == 'observation' and active else front) + a
            elif age == trail:
                word = (self.ANONYMOUS if regime == 'observation' and active else after) + b
            else:
                word = self.DECIDE if age > trail else self.WAIT
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.stage, self.closed = self.starts.index(self.age), False
        elif not self.closed and self.age - self.starts[self.stage] > self.delays[self.stage][1] and command in DRIVE:
            state = offered_trade(*self.deals[self.stage])
            social = self.values[self.stage] ^ int(regime == 'objective' and active)
            values = trade_values(state, social)
            chosen = DRIVE.index(command)
            state.apply_action_with_legality_check(state.legal_actions()[chosen])
            outcome = state.returns()
            actual = sum(outcome) if social else outcome[2]
            self.credit += actual == max(values)
            self.closed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.starts)

    @classmethod
    def remember(cls, word, prior, _command, law):
        if word in (1, 2):
            return (word - 1) ^ int(law == 'objective'), None, None, None
        goal, board, first, second = prior
        if cls.BOARD <= word < cls.FIRST:
            board = word - cls.BOARD
        elif cls.FIRST <= word < cls.SECOND:
            first = word - cls.FIRST
        elif cls.SECOND <= word < cls.ANONYMOUS:
            second = word - cls.SECOND
        elif cls.ANONYMOUS <= word < cls.DECIDE:
            if first is None:
                first = word - cls.ANONYMOUS
            else:
                second = word - cls.ANONYMOUS
        return goal, board, first, second

    @classmethod
    def expert(cls, word, state, _law):
        if word != cls.DECIDE:
            return KEEP
        goal, board, first, second = state
        values = trade_values(offered_trade(board, first, second), goal)
        return DRIVE[values.index(max(values))]


VORTEX_GOALS = ((.23, .14), (-.23, -.14), (.15, -.17), (-.15, .17))
THRUSTS = (KEEP, REVERSE, SECURE)


def flow(position, lift, command, revised, noise=(0., 0.)):
    angle, retention = (.77, .84) if revised else (.54, .81)
    horizontal = .147 * (int(command == REVERSE) - int(command == SECURE))
    return (retention * (cos(angle) * position - sin(angle) * lift) + horizontal + noise[0],
            retention * (sin(angle) * position + cos(angle) * lift) + noise[1])


@lru_cache(maxsize=2)
def steering_sequences(revised):
    endings = []
    for commands in product(THRUSTS, repeat=7):
        state = (0., 0.)
        for action in commands:
            state = flow(*state, action, revised)
        endings.append((state, commands))
    return tuple(min(endings, key=lambda item: sum((value - target) ** 2
                                                   for value, target in zip(item[0], goal, strict=True)))[1]
                 for goal in VORTEX_GOALS)


class RotatingFlow(DelayedChallenge):
    """Use one thrust axis to approach a target in a stochastic rotating flow."""

    horizon, baseline, ceiling = 121, .225, .975
    rates, scale, offset, modulus = (.99950, .00017, .00021, .00012), 47, 159, 65521
    BODY, BINS, LATCHED = 16, 129, 16900

    def initialize(self):
        self.starts = (0, *(30 * block + self.rng.randint(-2, 2) for block in range(1, 4)))
        self.goals = tuple(self.rng.randrange(4) for _ in self.starts)
        self.entry = tuple(tuple(self.rng.uniform(-.16, .16) for _ in range(2)) for _ in self.starts)
        self.noise = tuple(tuple(self.rng.uniform(-.003, .003) for _ in range(2)) for _ in range(self.horizon))
        self.block, self.grade, self.closed, self.credit = 0, self.rng.uniform(.988, 1.), False, 0.
        self.state = self.entry[0]

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1 + self.goals[self.starts.index(self.age)]
        elif self.closed:
            reading = self.LATCHED
        else:
            x, y = self.state
            if regime == 'observation' and active:
                y = 0.
            coordinates = (max(0, min(self.BINS - 1, round(64 * value) + 64)) for value in (x, y))
            left, right = coordinates
            reading = self.BODY + self.BINS * left + right
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block = self.starts.index(self.age)
            self.state, self.closed = self.entry[self.block], False
        elif not self.closed:
            if command == FAST:
                target = VORTEX_GOALS[self.goals[self.block] ^ int(regime == 'objective' and active)]
                error = sum(max(0., abs(actual - expected) - .056)
                            for actual, expected in zip(self.state, target, strict=True))
                self.credit += max(0., 1. - 5. * error)
                self.closed = True
            else:
                self.state = flow(*self.state, command, regime == 'dynamics' and active, self.noise[self.age])
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.starts)

    @classmethod
    def remember(cls, word, past, _command, law):
        if 1 <= word <= 4:
            return 0, (word - 1) ^ int(law == 'objective')
        tick, goal = past
        return tick + 1, goal

    @classmethod
    def expert(cls, word, state, law):
        tick, goal = state
        if word < cls.BODY or word == cls.LATCHED or tick < 12:
            return KEEP
        if tick < 19:
            return steering_sequences(law == 'dynamics')[goal][tick - 12]
        return FAST


class PreemptiveMailbox(DelayedChallenge):
    """Verify two live senders through a shared, replaceable acknowledgement slot."""

    horizon, baseline, ceiling = 129, .229, .979
    rates, scale, offset, modulus = (.99951, .00020, .00020, .00009), 43, 83, 257
    WAIT, REPORT, SHARED, SEALED = 9, 16, 24, 29
    FRESH = 7

    def initialize(self):
        self.starts = (0, *(32 * block + self.rng.randint(-2, 2) for block in range(1, 4)))
        self.goals = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.ready = tuple(tuple(self.rng.randint(3, 7) for _ in DRIVE) for _ in self.starts)
        self.delays = tuple(self.rng.random() for _ in range(self.horizon))
        self.censor = tuple(self.rng.random() for _ in range(self.horizon))
        self.credit, self.grade = 0, self.rng.uniform(.987, 1.)
        self.pending, self.closed, self.stage, self.last_success = None, False, 0, None
        self.recent = [-200, -200]

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1 + self.goals[self.starts.index(self.age)]
        elif self.closed:
            reading = self.SEALED
        elif self.pending is not None and self.pending[0] == self.age:
            _, owner, success = self.pending
            reading = self.SHARED + success if regime == 'observation' and active else self.REPORT + 2 * owner + success
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.stage = self.starts.index(self.age)
            self.pending, self.closed, self.last_success = None, False, None
            self.recent = [-200, -200]
        elif not self.closed:
            if self.pending is not None and self.pending[0] == self.age:
                _, owner, success = self.pending
                if success:
                    self.recent[owner], self.last_success = self.age, owner
                else:
                    self.recent[owner] = -200
                self.pending = None
            if command in DRIVE:
                owner = DRIVE.index(command)
                altered = regime == 'dynamics' and active
                local = self.age - self.starts[self.stage]
                eligible = local >= self.ready[self.stage][owner] + int(altered and owner == 1)
                lost = self.censor[self.age] < (.10 if regime == 'observation' and active else .035)
                delay = 1 + int(self.delays[self.age] < (.72 if altered else .38))
                self.pending = None if lost else (self.age + delay, owner, int(eligible))
            elif command == FAST:
                target = self.goals[self.stage] ^ int(regime == 'objective' and active)
                self.credit += self.last_success == target and all(self.age - time <= self.FRESH for time in self.recent)
                self.closed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.starts)

    @classmethod
    def remember(cls, word, past, command, law):
        if word in (1, 2):
            return 0, (word - 1) ^ int(law == 'objective'), (-200, -200), None, None, -200
        age, goal, seen, latest, pending, issued = past
        age += 1
        if command in DRIVE:
            pending, issued = DRIVE.index(command), age - 1
        if cls.REPORT <= word < cls.REPORT + 4 or word in (cls.SHARED, cls.SHARED + 1):
            owner = (word - cls.REPORT) // 2 if word < cls.SHARED else pending
            if owner is not None:
                present = bool(word & 1)
                ages = list(seen)
                ages[owner] = age if present else -200
                seen = tuple(ages)
                if present:
                    latest = owner
            pending = None
        elif age - issued >= 2:
            pending = None
        return age, goal, seen, latest, pending, issued

    @classmethod
    def expert(cls, word, memory, _law):
        age, goal, seen, recent, pending, _ = memory
        if age == 0 or word == cls.SEALED:
            return KEEP
        if recent == goal and all(age - time <= cls.FRESH for time in seen):
            return FAST
        if pending is not None:
            return KEEP
        other = 1 - goal
        return DRIVE[other if age - seen[other] > 4 else goal]


LENGTH_WEIGHT = (1, 2, 4, 8)
LENGTHS = (5, 4, 3, 2)
CHOOSE_LENGTH = (KEEP, FAST, SECURE, REVERSE)


def code_objective(weights, lengths, balanced):
    costs = tuple(weight * length for weight, length in zip(weights, lengths, strict=True))
    return max(costs) if balanced else sum(costs)


@lru_cache(maxsize=8192)
def shortest_code(weights, budget, balanced):
    # Best partial value for each occupied unit of binary prefix space.
    frontier = {0: (0, ())}
    for weight in weights:
        following = {}
        for used, (value, prior) in frontier.items():
            for place, length in zip(LENGTH_WEIGHT, LENGTHS, strict=True):
                total = used + place
                if total <= budget:
                    charge = weight * length
                    candidate = (max(value, charge) if balanced else value + charge, (*prior, length))
                    if total not in following or candidate < following[total]:
                        following[total] = candidate
        frontier = following
    return min(frontier.values())


class PrefixLengthAssignment(DelayedChallenge):
    """Choose permanent codeword lengths under a single shared prefix-space constraint."""

    horizon, baseline, ceiling = 107, .234, .984
    rates, scale, offset, modulus = (.99952, .00018, .00020, .00010), 31, 73, 1021
    SYMBOLS, WEIGHTS, CALLS, ORDERED_CALL, IDLE = 6, 20, 64, 81, 93

    def initialize(self):
        self.weights = tuple(self.rng.randrange(1, 8) for _ in range(self.SYMBOLS))
        self.order = tuple(self.rng.sample(range(self.SYMBOLS), self.SYMBOLS))
        self.preview = dict(zip(sorted(self.rng.sample(range(2, 50), self.SYMBOLS)), self.order, strict=True))
        self.requests = dict(zip(sorted(self.rng.sample(range(57, 103), self.SYMBOLS)), self.order, strict=True))
        self.lengths = [None] * self.SYMBOLS
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        reading = self.IDLE
        if self.age in self.preview:
            symbol = self.preview[self.age]
            reading = self.WEIGHTS + 7 * symbol + self.weights[symbol] - 1
        elif self.age in self.requests:
            reading = self.ORDERED_CALL if regime == 'observation' and active else self.CALLS + self.requests[self.age]
        return self.coded(reading, regime, active)

    def update(self, command, _regime, _active):
        if self.age in self.requests:
            self.lengths[self.requests[self.age]] = LENGTHS[CHOOSE_LENGTH.index(command)]
        self.fault(command)

    def quality(self, regime, active):
        bound = 26 if regime == 'dynamics' and active else 32
        if None in self.lengths or sum(1 << (5 - length) for length in self.lengths) > bound:
            return 0.
        balanced = regime == 'objective' and active
        value, _ = shortest_code(self.weights, bound, balanced)
        return self.grade if value == code_objective(self.weights, self.lengths, balanced) else 0.

    @classmethod
    def remember(cls, word, prior, _command, law):
        weights, order, next_symbol, solution, focus = prior if prior is not None else ((0,) * cls.SYMBOLS, (), 0, None, None)
        if cls.WEIGHTS <= word < cls.CALLS:
            symbol, weight = divmod(word - cls.WEIGHTS, 7)
            weights = (*weights[:symbol], weight + 1, *weights[symbol + 1:])
            order = (*order, symbol)
        if cls.CALLS <= word < cls.CALLS + cls.SYMBOLS or word == cls.ORDERED_CALL:
            if solution is None:
                _, solution = shortest_code(weights, 26 if law == 'dynamics' else 32, law == 'objective')
            focus = order[next_symbol] if word == cls.ORDERED_CALL else word - cls.CALLS
            next_symbol += 1
        return weights, order, next_symbol, solution, focus

    @classmethod
    def expert(cls, word, memory, _law):
        if cls.CALLS <= word < cls.CALLS + cls.SYMBOLS or word == cls.ORDERED_CALL:
            _, _, _, solution, focus = memory
            return CHOOSE_LENGTH[LENGTHS.index(solution[focus])]
        return KEEP


TASKS = {TRADES: TradeSettlement, VORTEX: RotatingFlow, MAILBOX: PreemptiveMailbox,
         CODE: PrefixLengthAssignment, REFUSAL: PreemptiveMailbox}


def check_history_requirement():
    task = PreemptiveMailbox
    decisions = []
    # The same anonymous success arrives after opposite issuers in the two histories.
    for last in (0, 1):
        track = (8, 0, (5, 6), 1 - last, last, 7)
        renewed = task.remember(task.SHARED + 1, track, KEEP, 'observation')
        decisions.append(task.expert(task.SHARED + 1, renewed, 'observation'))
    if decisions[0] != FAST or decisions[1] != DRIVE[0]:
        raise ValueError('a source-anonymous receipt must require different actions after different issue histories')

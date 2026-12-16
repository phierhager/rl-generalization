"""First-assessment mechanisms selected after the shared-program source seal."""

from functools import lru_cache
from itertools import product
from math import copysign, tanh

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


EUCHRE, TENDON, OVERLAP, CLAUSES, REFUSAL = (
    'native_euchre_trump_contract', 'slack_tendon_capture', 'stochastic_dual_service_overlap',
    'irreversible_clause_assembly', 'dual_service_unprotected',
)
NOMINATIONS = {EUCHRE: 'objective', TENDON: 'dynamics', OVERLAP: 'observation', CLAUSES: 'actions'}
MOVES = KEEP, FAST, SECURE, REVERSE


@lru_cache(maxsize=1)
def euchre():
    import pyspiel

    return pyspiel.load_game('euchre')


def card_strength(state, card):
    if card == state.right_bower():
        return 30
    if card == state.left_bower():
        return 29
    if card % 4 == state.trump_suit():
        return 20 + card // 4
    return card // 4


class EuchreContract(DelayedChallenge):
    """Bid a native trump contract, then manage the legal trick-play options."""

    horizon, baseline, ceiling = 101, .221, .971
    rates, scale, offset, modulus = (.99952, .00020, .00018, .00010), 59, 137, 2_147_483_647
    rounds, WAIT, PLAY = 4, 15, 32

    def initialize(self):
        self.starts = (0, *(25 * round_id + self.rng.randrange(-2, 3) for round_id in range(1, self.rounds)))
        self.plans = tuple(self.make_deal() for _ in self.starts)
        self.credit, self.grade = 0, self.rng.uniform(.986, 1.)
        self.hand, self.active_at, self.finished = -1, 0, True
        self.native, self.bought = None, False

    def make_deal(self):
        dealer = self.rng.randrange(4)
        hero = (dealer + 1) % 4
        partner = (hero + 2) % 4
        aims = self.rng.choice((0, 3)), self.rng.choice((1, 2))
        if self.rng.getrandbits(1):
            aims = aims[::-1]
        upcard = self.rng.choice([card for card in range(16, 20) if card % 4 not in aims])
        heroes = [8 + suit for suit in range(4)] + [16 + aims[0]]
        partners = [20 + aim for aim in aims] + list(aims) + [4 + aims[0]]
        remain = sorted(set(range(24)) - {*heroes, *partners, upcard})
        self.rng.shuffle(heroes)
        self.rng.shuffle(partners)
        self.rng.shuffle(remain)
        held = {hero: heroes, partner: partners, (hero + 1) % 4: remain[:5], dealer: remain[5:10]}
        deal = tuple(held[(dealer + turn) % 4][batch] for batch in range(5) for turn in range(4))
        delays = tuple(self.rng.randint(1, 3) for _ in range(5))
        return dealer, hero, aims, upcard, deal, delays

    def ready(self, hand):
        dealer, self.hero, aims, upcard, cards, self.delays = self.plans[hand]
        self.native = euchre().new_initial_state()
        for choice in (dealer, *cards, upcard, *(24,) * 4):
            self.native.apply_action_with_legality_check(choice)
        options = self.native.legal_actions()[1:]
        self.desired = tuple(options.index(25 + goal) for goal in aims)
        self.hand, self.finished = hand, False
        self.bought, self.accepted = False, False

    def observe(self, regime, active):
        reading = self.WAIT
        if self.age in self.starts:
            _, _, aims, upcard, _, _ = self.plans[self.starts.index(self.age)]
            available = tuple(suit for suit in range(4) if suit != upcard % 4)
            reading = 1 + 3 * available.index(aims[0]) + available.index(aims[1])
        elif self.bought and not self.finished and self.age >= self.active_at:
            live = self.native.legal_actions()
            holdings = sum(1 << card for card in live)
            stage = self.native.num_cards_played()
            if regime == 'observation' and active:
                stage = 0
            reading = self.PLAY + (stage << 24) + holdings
        return self.coded(reading, regime, active)

    def advance_others(self, altered):
        while not self.native.is_terminal() and self.native.current_player() != self.hero:
            recipient = self.native.current_player()
            legal = self.native.legal_actions()
            winner = self.native.current_trick().winner()
            partner = (recipient % 2 == self.hero % 2)
            if partner and winner == self.hero:
                action = min(legal, key=lambda card: card_strength(self.native, card))
            elif partner or altered:
                action = max(legal, key=lambda card: card_strength(self.native, card))
            else:
                action = self.rng.choice(legal)
            self.native.apply_action_with_legality_check(action)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.ready(self.starts.index(self.age))
            if command in (FAST, *DRIVE):
                index = (FAST, *DRIVE).index(command)
                self.accepted = index == self.desired[int(regime == 'objective' and active)]
                self.native.apply_action_with_legality_check(self.native.legal_actions()[1 + index])
                self.native.apply_action_with_legality_check(30)
                self.bought, self.active_at, self.plays = True, self.age + 1, 0
            else:
                self.finished = True
        elif self.bought and not self.finished and self.age >= self.active_at and command != KEEP:
            legal = sorted(self.native.legal_actions(), key=lambda card: card_strength(self.native, card))
            action = legal[-1] if command == FAST else legal[0] if command == SECURE else legal[len(legal) // 2]
            self.native.apply_action_with_legality_check(action)
            self.advance_others(regime == 'dynamics' and active)
            self.active_at, self.plays = self.age + self.delays[self.plays], self.plays + 1
            if self.native.is_terminal():
                self.finished = True
                self.credit += self.accepted and self.native.returns()[self.hero] > 0.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def expert(cls, reading, _memory, law):
        if 1 <= reading <= 9:
            first, last = divmod(reading - 1, 3)
            return (FAST, *DRIVE)[last if law == 'objective' else first]
        return FAST if reading >= cls.PLAY else KEEP


def tendon_step(spool, position, speed, drive, revised, gust=0.):
    spool = min(.96, max(-.96, spool + .112 * drive))
    gap = spool - position
    slack = .235 if revised else .165
    pull = copysign(.158 * tanh(5.5 * max(0., abs(gap) - slack)), gap)
    speed = (.52 if revised else .44) * speed + pull - .050 * position + gust
    return spool, position + speed, speed


class SlackTendon(DelayedChallenge):
    """Take up a one-sided drive gap and latch a moving load near a target."""

    horizon, baseline, ceiling = 117, .227, .977
    rates, scale, offset, modulus = (.99952, .00018, .00020, .00010), 47, 91, 2_097_143
    rounds, BINS, CENTER = 4, 101, 50
    BODY, STOP = 16, 1_035_000
    TARGETS = (-.43, -.29, .29, .43)

    def initialize(self):
        self.starts = (0, *(29 * round_id + self.rng.randrange(-2, 3) for round_id in range(1, self.rounds)))
        self.targets = tuple(self.rng.randrange(len(self.TARGETS)) for _ in range(self.rounds))
        self.positions = tuple(self.rng.uniform(-.105, .105) for _ in range(self.rounds))
        self.gusts = tuple(self.rng.uniform(-.005, .005) for _ in range(self.horizon))
        self.spool, self.position, self.speed = 0., self.positions[0], 0.
        self.block, self.closed, self.credit, self.grade = 0, False, 0., self.rng.uniform(.987, 1.)

    @classmethod
    def bin(cls, value):
        return max(0, min(cls.BINS - 1, round(cls.CENTER * value) + cls.CENTER))

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1 + self.targets[self.starts.index(self.age)]
        elif self.closed:
            reading = self.STOP
        else:
            measured = 0. if regime == 'observation' and active else self.spool
            reading = self.BODY + (self.bin(measured) * self.BINS + self.bin(self.position)) * self.BINS + self.bin(self.speed)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block = self.starts.index(self.age)
            self.spool, self.position, self.speed = 0., self.positions[self.block], 0.
            self.closed = False
        elif not self.closed:
            if command == FAST:
                sign = -1 if regime == 'objective' and active else 1
                target = sign * self.TARGETS[self.targets[self.block]]
                loss = 4. * max(0., abs(self.position - target) - .075) + 4.5 * max(0., abs(self.speed) - .065)
                self.credit += self.grade * max(0., 1. - loss)
                self.closed = True
            else:
                drive = int(command == REVERSE) - int(command == SECURE)
                self.spool, self.position, self.speed = tendon_step(self.spool, self.position, self.speed, drive,
                                                                    regime == 'dynamics' and active, self.gusts[self.age])
                self.closed = abs(self.position) > .86
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, command, law):
        if 1 <= reading <= len(cls.TARGETS):
            sign = -1 if law == 'objective' else 1
            return sign * cls.TARGETS[reading - 1], 0., 0., 0.
        if cls.BODY <= reading < cls.STOP and memory is not None:
            packed, motion = divmod(reading - cls.BODY, cls.BINS)
            motor, load = divmod(packed, cls.BINS)
            target, spool, _, _ = memory
            drive = int(command == REVERSE) - int(command == SECURE)
            spool = min(.96, max(-.96, spool + .112 * drive)) if law == 'observation' else (motor - cls.CENTER) / cls.CENTER
            return target, spool, (load - cls.CENTER) / cls.CENTER, (motion - cls.CENTER) / cls.CENTER
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if not cls.BODY <= reading < cls.STOP or memory is None:
            return KEEP
        target, spool, position, speed = memory
        error = target - position
        if abs(error) < .063 and abs(speed) < .052:
            return FAST
        slack = .235 if law == 'dynamics' else .165
        preferred = target + copysign(slack + .045, error - 2.9 * speed) + .48 * error - 2.1 * speed
        if preferred > spool + .045:
            return REVERSE
        if preferred < spool - .045:
            return SECURE
        return KEEP


class DualService(DelayedChallenge):
    """Irreversibly join two transient stochastic services after separate censored replies."""

    horizon, baseline, ceiling = 115, .229, .979
    rates, scale, offset, modulus = (.99951, .00021, .00018, .00010), 43, 57, 257
    rounds, WAIT, REPORT, SEALED = 4, 9, 16, 27

    def initialize(self):
        self.starts = (0, *(28 * round_id + self.rng.randrange(-2, 3) for round_id in range(1, self.rounds)))
        self.goals = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.ready = tuple(tuple(self.rng.randint(4, 8) for _ in DRIVE) for _ in self.starts)
        self.duration = tuple(tuple(self.rng.randint(12, 16) for _ in DRIVE) for _ in self.starts)
        self.censor = tuple(self.rng.random() for _ in range(self.horizon))
        self.delay = tuple(self.rng.random() for _ in range(self.horizon))
        self.block, self.last_report, self.closed, self.replies = 0, None, False, {}
        self.credit, self.grade = 0, self.rng.uniform(.987, 1.)

    def open_now(self, duty, altered):
        relative = self.age - self.starts[self.block]
        begin = self.ready[self.block][duty] + int(altered and duty == 1)
        return begin <= relative < begin + self.duration[self.block][duty]

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1 + self.goals[self.starts.index(self.age)]
        elif self.closed:
            reading = self.SEALED
        elif self.age in self.replies:
            channel, confirmed = self.replies[self.age]
            reading = self.REPORT + 2 * channel + confirmed
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block = self.starts.index(self.age)
            self.last_report, self.closed, self.replies = None, False, {}
        elif not self.closed:
            if self.age in self.replies and self.replies[self.age][1]:
                self.last_report = self.replies[self.age][0]
            changed = regime == 'dynamics' and active
            if command in DRIVE:
                channel = DRIVE.index(command)
                masked = regime == 'observation' and active
                if self.censor[self.age] >= (.22 if masked else .08):
                    delay = 1 + int(changed and self.delay[self.age] < .45)
                    self.replies.setdefault(self.age + delay, (channel, self.open_now(channel, changed)))
            elif command == FAST:
                desired = self.goals[self.block] ^ int(regime == 'objective' and active)
                current = self.last_report == desired and all(self.open_now(channel, changed) for channel in (0, 1))
                self.credit += current
                self.closed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, _command, law):
        if reading in (1, 2):
            return 0, reading - 1 ^ int(law == 'objective'), (-20, -20), None
        elapsed, goal, recent, last = memory
        elapsed += 1
        if cls.REPORT <= reading < cls.REPORT + 4:
            channel, positive = divmod(reading - cls.REPORT, 2)
            stamps = list(recent)
            stamps[channel] = elapsed if positive else -20
            recent = tuple(stamps)
            if positive:
                last = channel
        return elapsed, goal, recent, last

    @classmethod
    def expert(cls, reading, memory, _law):
        if reading in (1, 2, cls.SEALED):
            return KEEP
        elapsed, goal, recent, last = memory
        if last == goal and all(elapsed - at <= 3 for at in recent):
            return FAST
        if elapsed - recent[1 - goal] > 2:
            return DRIVE[1 - goal]
        return DRIVE[goal]


def satisfies(assignment, clause):
    left, right, target_left, target_right = clause
    return (assignment >> left & 1) == target_left or (assignment >> right & 1) == target_right


@lru_cache(maxsize=2048)
def optimum(clauses, weights, maximize):
    options = (assignment for assignment in range(1 << len(weights)) if all(satisfies(assignment, clause) for clause in clauses))
    select = max if maximize else min
    return select(options, key=lambda assignment: sum(weight for j, weight in enumerate(weights) if assignment >> j & 1))


class ClauseAssembly(DelayedChallenge):
    """Satisfy signed constraints under irreversible variable assignments in streamed order."""

    horizon, baseline, ceiling = 111, .234, .984
    rates, scale, offset, modulus = (.99952, .00019, .00020, .00009), 31, 71, 1021
    VARS, CLAUSE, COST, ASSIGN, IDLE = 8, 24, 336, 444, 490

    def initialize(self):
        planted = self.rng.randrange(1 << self.VARS)
        self.flip = self.rng.randrange(1 << self.VARS)
        clauses = []
        for _ in range(18):
            first, second = sorted(self.rng.sample(range(self.VARS), 2))
            candidates = tuple((first, second, a, b) for a, b in product((0, 1), repeat=2)
                               if satisfies(planted, (first, second, a, b)))
            clauses.append(self.rng.choice(candidates))
        weights = tuple(self.rng.randrange(1, 9) for _ in range(self.VARS))
        self.clauses, self.weights = tuple(clauses), weights
        self.preview = dict(zip(sorted(self.rng.sample(range(1, 66), len(clauses) + self.VARS)),
                                self.rng.sample(list(enumerate(self.clauses)) + list(enumerate(weights, start=len(clauses))),
                                                len(clauses) + self.VARS), strict=True))
        self.calls = dict(zip(sorted(self.rng.sample(range(68, 108), self.VARS)), self.rng.sample(range(self.VARS), self.VARS), strict=True))
        self.assigned, self.covered, self.grade = 0, 0, self.rng.uniform(.987, 1.)

    def sign(self, item, changed):
        left, right, p, q = item
        return left, right, p ^ int(changed and self.flip >> left & 1), q ^ int(changed and self.flip >> right & 1)

    def observe(self, regime, active):
        reading = self.IDLE
        if self.age in self.preview:
            index, item = self.preview[self.age]
            if index < len(self.clauses):
                left, right, p, q = self.sign(item, regime == 'dynamics' and active)
                reading = self.CLAUSE + 4 * (left * self.VARS + right) + 2 * p + q
            else:
                reading = self.COST + 8 * (index - len(self.clauses)) + item - 1
        elif self.age in self.calls:
            reading = self.ASSIGN + self.calls[self.age]
        return self.coded(reading, regime, active)

    def update(self, command, _regime, _active):
        if self.age in self.calls and command in DRIVE:
            bit = 1 << self.calls[self.age]
            self.covered |= bit
            if command == REVERSE:
                self.assigned |= bit
        self.fault(command)

    def quality(self, regime, active):
        if self.covered != (1 << self.VARS) - 1:
            return 0.
        clauses = tuple(self.sign(item, regime == 'dynamics' and active) for item in self.clauses)
        if not all(satisfies(self.assigned, item) for item in clauses):
            return 0.
        best = optimum(clauses, self.weights, regime == 'objective' and active)
        cost = lambda assignment: sum(w for j, w in enumerate(self.weights) if assignment >> j & 1)
        return self.grade if cost(best) == cost(self.assigned) else 0.

    @classmethod
    def remember(cls, reading, memory, _command, law):
        clauses, weights, choice = memory if memory is not None else ((), (0,) * cls.VARS, None)
        if cls.CLAUSE <= reading < cls.CLAUSE + 4 * cls.VARS**2:
            pair, signs = divmod(reading - cls.CLAUSE, 4)
            left, right = divmod(pair, cls.VARS)
            clauses = (*clauses, (left, right, signs // 2, signs % 2))
        elif cls.COST <= reading < cls.COST + 8 * cls.VARS:
            which, cost = divmod(reading - cls.COST, 8)
            weights = (*weights[:which], cost + 1, *weights[which + 1:])
        elif cls.ASSIGN <= reading < cls.ASSIGN + cls.VARS and choice is None:
            choice = optimum(clauses, weights, law == 'objective')
        return clauses, weights, choice

    @classmethod
    def expert(cls, reading, memory, _law):
        if cls.ASSIGN <= reading < cls.ASSIGN + cls.VARS:
            return DRIVE[memory[2] >> (reading - cls.ASSIGN) & 1]
        return KEEP


TASKS = {EUCHRE: EuchreContract, TENDON: SlackTendon, OVERLAP: DualService, CLAUSES: ClauseAssembly, REFUSAL: DualService}

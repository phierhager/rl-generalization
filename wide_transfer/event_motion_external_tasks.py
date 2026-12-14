"""First-assessment mechanisms selected after verifying the event learner seal."""

from functools import lru_cache
from math import copysign, tanh

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.shared_program_external_tasks import DualService, REFUSAL


EIGHTS, RAIL, RECEIPT, SCHEDULE = ('native_crazy_eights_suit_commitment', 'inelastic_rail_capture',
                                  'asynchronous_receipt_reconciliation', 'irreversible_setup_scheduling')
NOMINATIONS = {EIGHTS: 'objective', RAIL: 'dynamics', RECEIPT: 'observation', SCHEDULE: 'actions'}
CHOICES = FAST, *DRIVE


@lru_cache(maxsize=1)
def eights():
    import pyspiel

    return pyspiel.load_game('crazy_eights(players=2,max_turns=36,max_draw_cards=1,reshuffle=false,use_special_cards=false)')


class SuitCommitment(DelayedChallenge):
    """Make a requested wild-card declaration and finish a native shedding game."""

    rounds, WAIT, PLAY, DECLARE = 4, 19, 32, 1 << 53
    horizon, baseline, ceiling = 121, .221, .971
    rates, scale, offset, modulus = (.99951, .00021, .00019, .00009), 59, 113, 2_305_843_009_213_693_951

    def initialize(self):
        self.starts = (0, *(30 * index + self.rng.randrange(-2, 3) for index in range(1, self.rounds)))
        self.fixtures = tuple(self.deal() for _ in self.starts)
        self.game, self.credit, self.grade = None, 0, self.rng.uniform(.987, 1.)

    def deal(self):
        home, alternate, neutral = self.rng.sample(range(4), 3)
        hero = [4 * rank + home for rank in range(5)] + self.rng.sample(range(24, 28), 2)
        starter = 48 + neutral
        stock = [card for card in range(28, 52) if card % 4 != home and card != starter]
        self.rng.shuffle(hero)
        self.rng.shuffle(stock)
        dealer = self.rng.randrange(2)
        sequence = tuple(card for both in zip(hero, stock[:7], strict=True) for card in both)
        return home, alternate, neutral, dealer, sequence, starter, tuple(stock[7:])

    def observe(self, regime, active):
        reading = self.WAIT
        if self.age in self.starts:
            home, alternate, _, *_ = self.fixtures[self.starts.index(self.age)]
            reading = 1 + 4 * home + alternate
        elif self.game is not None and not self.game.is_terminal() and self.age >= self.next_play:
            if self.suit_choice():
                count = 0 if regime == 'observation' and active else min(self.declarations, 1)
                reading = self.DECLARE + self.neutral + 4 * count
            else:
                reading = self.PLAY + sum(1 << card for card in self.game.legal_actions() if 0 <= card < 52)
        return self.coded(reading, regime, active)

    def suit_choice(self):
        return self.game.legal_actions() == list(range(54, 58))

    def advance_opponent(self, attentive):
        while not self.game.is_terminal() and self.game.current_player() != self.hero:
            if self.game.is_chance_node():
                actions = self.game.legal_actions()
                choice = next((card for card in self.reserve if card in actions), actions[0])
            else:
                actions = self.game.legal_actions()
                allowed = [card for card in actions if card < 52]
                if attentive and allowed:
                    choice = max(allowed)
                else:
                    choice = next((value for value in (53, 52) if value in actions), actions[0])
            self.game.apply_action_with_legality_check(choice)

    def update(self, command, regime, active):
        if self.age in self.starts:
            index = self.starts.index(self.age)
            self.home, self.alternate, self.neutral, dealer, deal, starter, self.reserve = self.fixtures[index]
            self.hero = 1 - dealer
            self.game = eights().new_initial_state()
            for card in (52 + dealer, *deal, starter):
                self.game.apply_action_with_legality_check(card)
            self.accepted, self.declarations = False, 0
            self.next_play = self.age + 1
        elif (self.game is not None and not self.game.is_terminal() and self.age >= self.next_play
              and command in CHOICES):
            attentive = regime == 'dynamics' and active
            if self.suit_choice():
                available = [suit for suit in range(4) if suit != self.neutral]
                suit = available[CHOICES.index(command)]
                if not self.declarations:
                    aim = self.alternate if regime == 'objective' and active else self.home
                    self.accepted = suit == aim
                self.declarations += 1
                self.game.apply_action_with_legality_check(54 + suit)
            else:
                legal = self.game.legal_actions()
                cards = [card for card in legal if card < 52]
                plain = [card for card in cards if card not in range(24, 28)]
                if command == FAST:
                    chosen = (plain or cards or legal)[0]
                elif command == SECURE:
                    chosen = (cards or legal)[-1]
                else:
                    chosen = next((card for card in cards if card in range(24, 28)), (cards or legal)[0])
                self.game.apply_action_with_legality_check(chosen)
            self.advance_opponent(attentive)
            if self.game.is_terminal():
                payout = self.game.returns()
                self.credit += self.accepted and payout[self.hero] == 0. and payout[1 - self.hero] < 0.
            elif not self.suit_choice():
                self.next_play = self.age + (2 if attentive and self.rng.random() < .15 else 1)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, last, law):
        if 1 <= reading <= 16:
            home, alternative = divmod(reading - 1, 4)
            return home, alternative, 0, reading
        home, alternative, count, previous = memory
        count += previous >= cls.DECLARE and last in CHOICES
        return home, alternative, count, reading

    @classmethod
    def expert(cls, reading, memory, law):
        if reading >= cls.DECLARE:
            home, alternative, count, _ = memory
            aim = alternative if law == 'objective' and not count else home
            available = [suit for suit in range(4) if suit != (reading - cls.DECLARE) % 4]
            return CHOICES[available.index(aim)]
        return FAST if reading >= cls.PLAY else KEEP


def rail_motion(position, speed, command, changed, wind=0.):
    boundary, retention, restitution = (.76, .88, .69) if changed else (.82, .81, .49)
    drive = int(command == REVERSE) - int(command == SECURE)
    speed = retention * speed + .111 * drive - .017 * tanh(5. * speed) - .013 * position + wind
    speed = max(-.33, min(.33, speed))
    position += speed
    if abs(position) > boundary:
        position = copysign(boundary - restitution * (abs(position) - boundary), position)
        speed *= -restitution
    return position, speed


class ReboundCapture(DelayedChallenge):
    """Control inelastic rebounds on a bounded rail before an irreversible catch."""

    rounds, BINS, UNITS, BODY, LATCHED = 4, 129, 64, 16, 16900
    TARGETS = (-.55, -.29, .29, .55)
    horizon, baseline, ceiling = 121, .225, .975
    rates, scale, offset, modulus = (.99952, .00019, .00020, .00009), 47, 151, 65521

    def initialize(self):
        self.starts = (0, *(30 * block + self.rng.randrange(-3, 4) for block in range(1, self.rounds)))
        self.goals = tuple(self.rng.randrange(len(self.TARGETS)) for _ in self.starts)
        self.arrivals = tuple((self.rng.uniform(-.69, .69), self.rng.uniform(-.20, .20)) for _ in self.starts)
        self.wind = tuple(self.rng.uniform(-.007, .007) for _ in range(self.horizon))
        self.block, self.closed, self.credit, self.grade = 0, False, 0., self.rng.uniform(.987, 1.)
        self.position, self.speed = self.arrivals[0]

    @classmethod
    def bin(cls, value):
        return max(0, min(cls.BINS - 1, round(cls.UNITS * value) + cls.UNITS))

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1 + self.goals[self.starts.index(self.age)]
        elif self.closed:
            reading = self.LATCHED
        else:
            visible = 0. if regime == 'observation' and active else self.speed
            reading = self.BODY + self.BINS * self.bin(self.position) + self.bin(visible)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block = self.starts.index(self.age)
            self.position, self.speed = self.arrivals[self.block]
            self.closed = False
        elif not self.closed:
            if command == FAST:
                target = self.TARGETS[self.goals[self.block]] * (-1 if regime == 'objective' and active else 1)
                error = 4. * max(0., abs(self.position - target) - .078) + 4. * max(0., abs(self.speed) - .088)
                self.credit += max(0., 1. - error)
                self.closed = True
            else:
                self.position, self.speed = rail_motion(self.position, self.speed, command,
                                                        regime == 'dynamics' and active, self.wind[self.age])
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, last, law):
        if 1 <= reading <= len(cls.TARGETS):
            goal = cls.TARGETS[reading - 1] * (-1 if law == 'objective' else 1)
            return goal, None, 0.
        if cls.BODY <= reading < cls.LATCHED:
            p, v = ((word - cls.UNITS) / cls.UNITS for word in divmod(reading - cls.BODY, cls.BINS))
            goal, previous, _ = memory
            v = p - previous if law == 'observation' and previous is not None else v
            return goal, p, v
        return memory

    @classmethod
    def expert(cls, reading, memory, law):
        if not cls.BODY <= reading < cls.LATCHED:
            return KEEP
        target, current, velocity = memory
        error = target - current
        if abs(error) < .061 and abs(velocity) < .071:
            return FAST
        desired = max(-.22, min(.22, .55 * error))
        return min((KEEP, *DRIVE), key=lambda a: abs(rail_motion(current, velocity, a, law == 'dynamics')[1] - desired))


class ReceiptReconciliation(DelayedChallenge):
    """Bind asynchronous replies to their earlier issue receipts before settling."""

    rounds, WAIT, ISSUE, REPORT, SETTLE, DONE = 4, 9, 20, 48, 90, 91
    horizon, baseline, ceiling = 121, .229, .979
    rates, scale, offset, modulus = (.99951, .00020, .00019, .00010), 43, 61, 251

    def initialize(self):
        self.starts = (0, *(30 * index + self.rng.randrange(-2, 3) for index in range(1, self.rounds)))
        self.goals = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.tickets = tuple(tuple(self.rng.sample(range(6), 2)) for _ in self.starts)
        self.payloads = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.delays = tuple((self.rng.randint(5, 9), self.rng.randint(6, 10)) for _ in self.starts)
        self.settlements = tuple(start + self.rng.randint(20, 23) for start in self.starts)
        self.notice = tuple(self.rng.randrange(0, 4) for _ in self.starts)
        self.grade, self.credit, self.block = self.rng.uniform(.987, 1.), 0, 0
        self.dispatched, self.inbox, self.issue, self.closed = set(), {}, None, False

    def observe(self, regime, active):
        reading = self.WAIT
        if self.age in self.starts:
            reading = 1 + self.goals[self.starts.index(self.age)]
        elif self.age == self.settlements[self.block]:
            reading = self.SETTLE
        elif self.closed:
            reading = self.DONE
        elif self.issue is not None:
            ticket, slot = self.issue
            reading = self.ISSUE + 2 * ticket + slot
        elif self.age in self.inbox:
            ticket, slot, data = self.inbox[self.age]
            slot = 2 if regime == 'observation' and active else slot
            reading = self.REPORT + 6 * ticket + 2 * slot + data
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        self.issue = None
        if self.age in self.starts:
            self.block = self.starts.index(self.age)
            self.dispatched, self.inbox, self.closed = set(), {}, False
        elif self.age == self.settlements[self.block]:
            goal = self.goals[self.block] ^ int(regime == 'objective' and active)
            slot = goal ^ self.payloads[self.block]
            self.credit += len(self.dispatched) == 2 and command == DRIVE[slot]
            self.closed = True
        elif self.age < self.settlements[self.block] - 13 and command in DRIVE:
            slot = DRIVE.index(command)
            if slot not in self.dispatched:
                self.dispatched.add(slot)
                ticket = self.tickets[self.block][slot]
                self.issue = ticket, slot
                change = regime == 'dynamics' and active
                delay = self.delays[self.block][slot ^ int(change)] + int(change)
                arrival = self.age + delay + (self.notice[self.block] if slot == (self.block % 2) else 0)
                while arrival in self.inbox:
                    arrival += 1
                self.inbox[arrival] = ticket, slot, self.payloads[self.block] ^ slot
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, last, law):
        if reading in (1, 2):
            goal = (reading - 1) ^ int(law == 'objective')
            return goal, (None,) * 6, (None,) * 6
        goal, issued, replies = memory
        if cls.ISSUE <= reading < cls.ISSUE + 12:
            ticket, slot = divmod(reading - cls.ISSUE, 2)
            issued = (*issued[:ticket], slot, *issued[ticket + 1:])
        elif cls.REPORT <= reading < cls.REPORT + 36:
            ticket, report = divmod(reading - cls.REPORT, 6)
            replies = (*replies[:ticket], report % 2, *replies[ticket + 1:])
        return goal, issued, replies

    @classmethod
    def expert(cls, reading, memory, _law):
        goal, issued, replies = memory
        if reading in (1, 2, cls.DONE):
            return KEEP
        if reading == cls.SETTLE:
            return next((DRIVE[slot] for slot, payload in zip(issued, replies, strict=True)
                         if slot is not None and payload == goal), KEEP)
        return next((DRIVE[slot] for slot in (0, 1) if slot not in issued), KEEP)


def schedule_move(jobs, time, filled, setup, command, slow):
    if command == KEEP:
        return time + 1, filled, setup, None
    if command == FAST:
        return time + 1, filled, 1 - setup, None
    lane = DRIVE.index(command)
    for index in range(lane, len(jobs), 2):
        release, duration, deadline, mode, _ = jobs[index]
        if filled >> index & 1 or not release <= time <= deadline:
            continue
        finish = time + duration + int(mode != setup) + int(slow and mode == 1)
        return finish, filled | (1 << index), mode, index if finish <= deadline else None
    return time + 1, filled, setup, None


@lru_cache(maxsize=220_000)
def schedule(jobs, time, filled, setup, reverse, slow):
    if time >= 18:
        return 0, KEEP
    best, picked = -1, KEEP
    for command in (KEEP, FAST, *DRIVE):
        finish, updated, orientation, completed = schedule_move(jobs, time, filled, setup, command, slow)
        score, _ = schedule(jobs, finish, updated, orientation, reverse, slow)
        if completed is not None:
            value = jobs[completed][-1]
            score += 7 - value if reverse else value
        if score > best:
            best, picked = score, command
    return best, picked


class SetupScheduling(DelayedChallenge):
    """Schedule released jobs under deadlines and sequence-dependent setup delays."""

    JOBS, CATALOGUE, WORK, IDLE = 7, 16, 48000, 3
    horizon, baseline, ceiling = 103, .233, .983
    rates, scale, offset, modulus = (.99951, .00020, .00020, .00009), 37, 113, 131071

    def initialize(self):
        rows = []
        for _ in range(self.JOBS):
            release = self.rng.randrange(0, 9)
            deadline = min(18, release + self.rng.randrange(5, 13))
            rows.append((release, self.rng.randrange(1, 4), deadline, self.rng.randrange(2), self.rng.randrange(1, 7)))
        self.jobs = tuple(rows)
        self.preview = dict(zip(self.rng.sample(range(2, 39), self.JOBS), range(self.JOBS), strict=True))
        self.start = self.rng.randrange(52, 60)
        self.filled, self.mode, self.credit, self.free = 0, 0, 0, 0
        self.grade = self.rng.uniform(.987, 1.)

    @classmethod
    def pack(cls, index, job):
        r, work, limit, mode, value = job
        return cls.CATALOGUE + ((((index * 9 + r) * 3 + work - 1) * 19 + limit) * 2 + mode) * 6 + value - 1

    @classmethod
    def unpack(cls, reading):
        packed, value = divmod(reading - cls.CATALOGUE, 6)
        packed, mode = divmod(packed, 2)
        packed, limit = divmod(packed, 19)
        packed, work = divmod(packed, 3)
        index, release = divmod(packed, 9)
        return index, (release, work + 1, limit, mode, value + 1)

    def observe(self, regime, active):
        relative = self.age - self.start
        if self.age in self.preview:
            index = self.preview[self.age]
            reading = self.pack(index, self.jobs[index])
        elif 0 <= relative < 18 and relative >= self.free:
            # In the masked law, the machine's own preceding decisions already determine the setup.
            mode = 0 if regime == 'observation' and active else self.mode
            reading = self.WORK + 256 * relative + 2 * self.filled + mode
        else:
            reading = self.IDLE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        relative = self.age - self.start
        if 0 <= relative < 18 and relative >= self.free:
            self.free, self.filled, self.mode, completed = schedule_move(
                self.jobs, relative, self.filled, self.mode, command, regime == 'dynamics' and active)
            if completed is not None:
                value = self.jobs[completed][-1]
                self.credit += 7 - value if regime == 'objective' and active else value
        self.fault(command)

    def quality(self, regime, active):
        optimum, _ = schedule(self.jobs, 0, 0, 0, regime == 'objective' and active, regime == 'dynamics' and active)
        return min(1., self.grade * self.credit / max(1, optimum))

    @classmethod
    def remember(cls, reading, memory, last, law):
        jobs, mode, previous = memory if memory is not None else ((None,) * cls.JOBS, 0, cls.IDLE)
        if cls.CATALOGUE <= reading < cls.WORK:
            index, job = cls.unpack(reading)
            jobs = (*jobs[:index], job, *jobs[index + 1:])
        elif law == 'observation' and previous >= cls.WORK:
            relative, suffix = divmod(previous - cls.WORK, 256)
            _, _, mode, _ = schedule_move(jobs, relative, suffix // 2, mode, last, False)
        return jobs, mode, reading

    @classmethod
    def expert(cls, reading, memory, law):
        if reading < cls.WORK:
            return KEEP
        jobs, mode, _ = memory
        relative, suffix = divmod(reading - cls.WORK, 256)
        return schedule(jobs, relative, suffix // 2, mode if law == 'observation' else suffix % 2,
                        law == 'objective', law == 'dynamics')[1]


TASKS = {EIGHTS: SuitCommitment, RAIL: ReboundCapture, RECEIPT: ReceiptReconciliation,
         SCHEDULE: SetupScheduling, REFUSAL: DualService}

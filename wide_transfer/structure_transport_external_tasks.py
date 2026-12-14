"""New native, continuous, latent queue and irreversible alignment regimes."""

from functools import lru_cache
from itertools import combinations
from random import Random

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


MORPION, STORE, QUEUE, ALIGNMENT, REFUSAL = (
    'native_morpion_line_continuation', 'phase_change_thermal_store', 'half_duplex_acknowledgment_queue',
    'irreversible_affine_gap_alignment', 'half_duplex_unprotected',
)
NOMINATIONS = {MORPION: 'objective', STORE: 'dynamics', QUEUE: 'observation', ALIGNMENT: 'actions'}


@lru_cache(maxsize=1)
def morpion():
    import pyspiel

    return pyspiel.load_game('morpion_solitaire')


def morpion_position(prefix):
    state = morpion().new_initial_state()
    for command in prefix:
        state.apply_action_with_legality_check(command)
    return state


def line_values(state, command):
    result = state.child(command)
    opportunities = len(result.legal_actions())
    while not result.is_terminal():
        result.apply_action_with_legality_check(min(result.legal_actions()))
    return int(result.returns()[0]), opportunities


@lru_cache(maxsize=512)
def native_continuation(prefix, command):
    return line_values(morpion_position(prefix), command)


@lru_cache(maxsize=1)
def line_catalogue():
    rng = Random('morpion-alternative-continuations')
    profiles = set()
    for _ in range(96):
        state = morpion().new_initial_state()
        route = []
        for _ in range(rng.randint(7, 17)):
            commands = state.legal_actions()
            if len(commands) < 2:
                break
            command = rng.choice(commands)
            route.append(command)
            state.apply_action_with_legality_check(command)
        commands = state.legal_actions()
        if len(commands) < 2:
            continue
        proposed = sorted(rng.sample(commands, min(len(commands), 8)))
        measured = [(command, line_values(state, command)) for command in proposed]
        for (first, left), (second, right) in combinations(measured, 2):
            if (left[0] - right[0]) * (left[1] - right[1]) < 0:
                profiles.add((tuple(route), (first, second), (left, right)))
    if len(profiles) < 16:
        raise ValueError('native line continuations require a diverse set of strict objective disagreements')
    return tuple(sorted(profiles))


class LineContinuation(DelayedChallenge):
    """Commit a native line with competing terminal score and immediate option value."""

    horizon, baseline, ceiling = 113, .221, .971
    rates, scale, offset, modulus = (.99952, .00018, .00020, .00010), 17, 63, 4099
    IDLE, CLOSED, OFFER = 8, 9, 32

    def initialize(self):
        self.starts = (0, *(28 * i + self.rng.randint(-2, 2) for i in range(1, 4)))
        self.profiles = tuple(self.rng.randrange(len(line_catalogue())) for _ in self.starts)
        self.criteria = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.wait = tuple(self.rng.randint(8, 12) for _ in self.starts)
        self.block, self.closed, self.credit = 0, False, 0.
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        revised = regime == 'dynamics' and active
        if self.age in self.starts:
            reading = 1 + self.criteria[self.starts.index(self.age)]
        elif self.closed:
            reading = self.CLOSED
        elif self.age - self.starts[self.block] >= self.wait[self.block] + int(revised):
            reading = self.OFFER + 2 * self.profiles[self.block] + int(revised)
        else:
            reading = self.IDLE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        revised = regime == 'dynamics' and active
        if self.age in self.starts:
            self.block, self.closed = self.starts.index(self.age), False
        elif (not self.closed and command in DRIVE
              and self.age - self.starts[self.block] >= self.wait[self.block] + int(revised)):
            prefix, actions, values = line_catalogue()[self.profiles[self.block]]
            selected = DRIVE.index(command) ^ int(revised)
            outcome = native_continuation(prefix, actions[selected])
            criterion = self.criteria[self.block] ^ int(regime == 'objective' and active)
            self.credit += outcome[criterion] == max(result[criterion] for result in values)
            self.closed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.starts)

    @classmethod
    def remember(cls, word, previous, _command, law):
        return (word - 1) ^ int(law == 'objective') if word in (1, 2) else previous

    @classmethod
    def expert(cls, word, criterion, _law):
        if word < cls.OFFER:
            return KEEP
        profile, flip = divmod(word - cls.OFFER, 2)
        values = line_catalogue()[profile][2]
        return DRIVE[int(values[1][criterion] > values[0][criterion]) ^ flip]


class ThermalStore(DelayedChallenge):
    """Charge a phase-change buffer and serve separately marked heat pulses."""

    horizon, baseline, ceiling = 123, .227, .977
    rates, scale, offset, modulus = (.99950, .00017, .00021, .00012), 53, 49, 65537
    AT_PULSE, SIDE_WIDTH = 1000, 400

    def initialize(self):
        self.pulses = tuple(11 + 11 * j + self.rng.randint(-1, 1) for j in range(10))
        self.loads = tuple(self.rng.uniform(.49, .59) for _ in self.pulses)
        self.side = tuple(self.rng.getrandbits(1) for _ in self.pulses)
        self.disturbance = tuple(self.rng.uniform(-.003, .003) for _ in range(self.horizon))
        self.enthalpy, self.pulse, self.credit = self.rng.uniform(.06, .17), 0, 0.
        self.grade = self.rng.uniform(.985, 1.)

    def observe(self, regime, active):
        phase_fraction = min(20, round(20. * self.enthalpy))
        temperature = (4 if .31 <= self.enthalpy <= .77 else round(15. * self.enthalpy))
        pulse = self.pulse < len(self.pulses) and self.age == self.pulses[self.pulse]
        flags = self.AT_PULSE + self.SIDE_WIDTH * self.side[self.pulse] if pulse else 0
        if regime == 'observation' and active:
            phase_fraction = 0
        return self.coded(flags + 21 * temperature + phase_fraction, regime, active)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        if self.pulse < len(self.pulses) and self.age == self.pulses[self.pulse]:
            expected = DRIVE[self.side[self.pulse] ^ int(regime == 'objective' and active)]
            if command == expected:
                served = min(self.enthalpy, self.loads[self.pulse])
                self.credit += served / self.loads[self.pulse]
                self.enthalpy -= served
            elif command in DRIVE:
                self.enthalpy = max(0., self.enthalpy - .34)
            self.pulse += 1
        rate = (.145 if altered else .176) * (1. - .45 * self.enthalpy) if command == FAST else 0.
        loss = (.020 if altered else .013) * self.enthalpy
        self.enthalpy = min(1., max(0., self.enthalpy + rate - loss + self.disturbance[self.age]))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.pulses)

    @classmethod
    def expert(cls, word, _memory, law):
        if word >= cls.AT_PULSE:
            return DRIVE[((word - cls.AT_PULSE) // cls.SIDE_WIDTH) ^ int(law == 'objective')]
        return FAST


class HalfDuplexQueue(DelayedChallenge):
    """Two senders share a serial acknowledgement server with backpressure."""

    horizon, baseline, ceiling = 137, .228, .978
    rates, scale, offset, modulus = (.99951, .00020, .00021, .00008), 29, 79, 257
    WAIT, REPORT, ANONYMOUS, CLOSED = 9, 16, 24, 29
    RECENCY = 8

    def initialize(self):
        self.starts = (0, *(34 * j + self.rng.randint(-2, 2) for j in range(1, 4)))
        self.goals = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.ready = tuple(tuple(self.rng.randint(3, 6) for _ in DRIVE) for _ in self.starts)
        self.waits = tuple(self.rng.random() for _ in range(self.horizon))
        self.erasures = tuple(self.rng.random() < .035 for _ in range(self.horizon))
        self.fifo, self.closed, self.block, self.credit = [], False, 0, 0.
        self.seen, self.last_success = [-100, -100], None
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age in self.starts:
            reading = 1 + self.goals[self.starts.index(self.age)]
        elif self.closed:
            reading = self.CLOSED
        elif self.fifo and self.fifo[0][0] == self.age:
            _, owner, flag, erased = self.fifo[0]
            if erased:
                reading = self.WAIT
            elif regime == 'observation' and active:
                reading = self.REPORT + 2 * owner + flag
            else:
                reading = self.ANONYMOUS + flag
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block, self.fifo, self.closed = self.starts.index(self.age), [], False
            self.seen, self.last_success = [-100, -100], None
        elif not self.closed:
            if self.fifo and self.fifo[0][0] == self.age:
                _, owner, flag, erased = self.fifo.pop(0)
                if not erased:
                    self.seen[owner] = self.age if flag else -100
                    if flag:
                        self.last_success = owner
            if command in DRIVE and len(self.fifo) < 2:
                owner = DRIVE.index(command)
                altered = regime == 'dynamics' and active
                delay = 1 + int(self.waits[self.age] < (.84 if altered else .40))
                head = self.fifo[-1][0] if self.fifo else self.age
                ready = self.age - self.starts[self.block] >= self.ready[self.block][owner] + int(altered)
                self.fifo.append((head + delay, owner, int(ready), self.erasures[self.age]))
            elif command == FAST:
                target = self.goals[self.block] ^ int(regime == 'objective' and active)
                self.credit += (self.last_success == target and not self.fifo
                                and all(self.age - stamp <= self.RECENCY for stamp in self.seen))
                self.closed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.starts)

    @classmethod
    def remember(cls, word, previous, command, law):
        if word in (1, 2):
            return 0, (word - 1) ^ int(law == 'objective'), (-100, -100), None, None, -100
        age, target, seen, latest, pending, issued = previous
        age += 1
        if command in DRIVE:
            pending, issued = DRIVE.index(command), age - 1
        if cls.REPORT <= word < cls.REPORT + 4 or word in (cls.ANONYMOUS, cls.ANONYMOUS + 1):
            owner = (word - cls.REPORT) // 2 if word < cls.ANONYMOUS else pending
            if owner is not None:
                stamps = list(seen)
                stamps[owner] = age if word & 1 else -100
                seen = tuple(stamps)
                if word & 1:
                    latest = owner
            pending = None
        elif age - issued >= 2:
            pending = None
        return age, target, seen, latest, pending, issued

    @classmethod
    def expert(cls, word, memory, _law):
        age, target, seen, latest, pending, _ = memory
        if not age or word == cls.CLOSED:
            return KEEP
        if pending is not None:
            return KEEP
        if latest == target and all(age - stamp <= cls.RECENCY for stamp in seen):
            return FAST
        other = target ^ 1
        return DRIVE[other if age - seen[other] > 4 else target]


ALIGN = {FAST: (1, 1), SECURE: (1, 0), REVERSE: (0, 1)}


def alignment_charge(first, second, i, j, previous, command, revised, objective):
    if command == FAST:
        return (5 if revised else 4) * int(first[i] != second[j])
    return (1 if objective else 2) + (4 if objective else 2) * int(previous != command)


@lru_cache(maxsize=32768)
def best_alignment(first, second, i, j, previous, revised, objective):
    if i == len(first) and j == len(second):
        return 0, ()
    choices = []
    for command, (left, right) in ALIGN.items():
        if i + left <= len(first) and j + right <= len(second):
            increment = alignment_charge(first, second, i, j, previous, command, revised, objective)
            reward, suffix = best_alignment(first, second, i + left, j + right, command, revised, objective)
            choices.append((increment + reward, (command, *suffix)))
    return min(choices)


class AffineGapAlignment(DelayedChallenge):
    """Align two observed strings through one permanent sequence of local edits."""

    horizon, baseline, ceiling = 105, .233, .983
    rates, scale, offset, modulus = (.99952, .00019, .00019, .00010), 31, 63, 4099
    LEFT, RIGHT, MASKED, WORK, DONE, WAIT = 16, 128, 256, 512, 640, 641
    SIZE, BEGIN = (6, 7), 41

    def initialize(self):
        self.strings = tuple(tuple(self.rng.randrange(4) for _ in range(size)) for size in self.SIZE)
        symbols = tuple((side, index) for side, size in enumerate(self.SIZE) for index in range(size))
        self.preview = dict(zip(sorted(self.rng.sample(range(2, 35), len(symbols))), symbols, strict=True))
        self.i = self.j = self.cost = 0
        self.plan = []
        self.invalid = False
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age in self.preview:
            side, index = self.preview[self.age]
            if regime == 'observation' and active:
                prefix = self.MASKED
            else:
                prefix = self.RIGHT if side else self.LEFT
            reading = prefix + 4 * index + self.strings[side][index]
        elif self.age >= self.BEGIN:
            reading = self.DONE if (self.i, self.j) == self.SIZE or self.invalid else self.WORK + 8 * self.i + self.j
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age >= self.BEGIN and (self.i, self.j) != self.SIZE and not self.invalid and command != KEEP:
            left, right = ALIGN[command]
            if self.i + left > self.SIZE[0] or self.j + right > self.SIZE[1]:
                self.invalid = True
            else:
                previous = self.plan[-1] if self.plan else KEEP
                self.cost += alignment_charge(*self.strings, self.i, self.j, previous, command,
                                              regime == 'dynamics' and active, regime == 'objective' and active)
                self.plan.append(command)
                self.i, self.j = self.i + left, self.j + right
        self.fault(command)

    def quality(self, regime, active):
        if (self.i, self.j) != self.SIZE or self.invalid:
            return 0.
        best, _ = best_alignment(*self.strings, 0, 0, KEEP, regime == 'dynamics' and active,
                                 regime == 'objective' and active)
        return self.grade * max(0., 1. - .15 * (self.cost - best))

    @classmethod
    def remember(cls, word, previous, _command, law):
        strings, plan, position = previous if previous is not None else (((), ()), (), 0)
        if cls.LEFT <= word < cls.WORK:
            if law == 'observation':
                side = int(len(strings[0]) == cls.SIZE[0])
                encoded = word - cls.MASKED
            else:
                side = int(word >= cls.RIGHT)
                encoded = word - (cls.RIGHT if side else cls.LEFT)
            index, symbol = divmod(encoded, 4)
            if index != len(strings[side]):
                raise ValueError('the public catalogue preserves order within each string')
            parts = list(strings)
            parts[side] = (*parts[side], symbol)
            strings = tuple(parts)
        if cls.WORK <= word < cls.DONE:
            if not plan:
                _, plan = best_alignment(*strings, 0, 0, KEEP, law == 'dynamics', law == 'objective')
            return strings, plan, position + 1
        return strings, plan, position

    @classmethod
    def expert(cls, word, memory, _law):
        if cls.WORK <= word < cls.DONE:
            _, plan, position = memory
            return plan[position - 1]
        return KEEP


TASKS = {MORPION: LineContinuation, STORE: ThermalStore, QUEUE: HalfDuplexQueue,
         ALIGNMENT: AffineGapAlignment, REFUSAL: HalfDuplexQueue}


def check_history_requirement():
    task = HalfDuplexQueue
    decisions = []
    for owner in (0, 1):
        prior = (8, 0, (5, 6), 1 - owner, owner, 7)
        history = task.remember(task.ANONYMOUS + 1, prior, KEEP, 'stationary')
        decisions.append(task.expert(task.ANONYMOUS + 1, history, 'stationary'))
    if decisions != [FAST, DRIVE[0]]:
        raise ValueError('anonymous queue receipts must require opposite continuations after different histories')

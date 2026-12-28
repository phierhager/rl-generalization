"""New auction, siphon, retransmission and triangulation mechanisms."""

from functools import lru_cache
from math import sqrt

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structure_transport_external_tasks import HalfDuplexQueue


AUCTION, SIPHON, BACKOFF, TRIANGLE, REFUSAL = (
    'native_first_price_auction_commitment', 'hysteretic_siphon_service', 'collision_backoff_receipts',
    'irreversible_weighted_triangulation', 'backoff_receipts_unprotected',
)
NOMINATIONS = {AUCTION: 'objective', SIPHON: 'dynamics', BACKOFF: 'observation', TRIANGLE: 'actions'}


@lru_cache(maxsize=1)
def auction():
    import pyspiel

    return pyspiel.load_game('first_sealed_auction')


PROFILES = tuple((own, other, standing) for own in range(5, 11) for other in range(own, 11)
                 for standing in range(1, own - 2))


@lru_cache(maxsize=1024)
def auction_value(profile, bid, revised):
    own, rival, standing = profile
    state = auction().new_initial_state()
    for action in (own, rival, bid, own - 1 if revised else standing):
        state.apply_action_with_legality_check(action)
    terminals = ((state, 1.),) if state.is_terminal() else tuple((state.child(winner), probability)
                                                                 for winner, probability in state.chance_outcomes())
    returns = tuple((node.returns()[0], probability) for node, probability in terminals)
    return sum(value * mass for value, mass in returns), sum(mass for value, mass in returns if value > 0.)


def bids(profile):
    return profile[2], profile[0] - 1


def bids_values(index, revised):
    profile = PROFILES[index]
    return tuple(auction_value(profile, bid, revised) for bid in bids(profile))


class AuctionCommitment(DelayedChallenge):
    """Select two native legal bids under profit and allocation objectives."""

    horizon, baseline, ceiling = 111, .223, .973
    rates, scale, offset, modulus = (.99952, .00018, .00020, .00010), 23, 77, 4099
    WAIT, CLOSED, OFFER = 9, 11, 24

    def initialize(self):
        self.starts = (0, *(27 * index + self.rng.randint(-2, 2) for index in range(1, 4)))
        self.market = tuple(self.rng.randrange(len(PROFILES)) for _ in self.starts)
        self.criteria = tuple(self.rng.getrandbits(1) for _ in self.starts)
        self.wait = tuple(self.rng.randint(6, 12) for _ in self.starts)
        self.block, self.closed, self.credit = 0, False, 0.
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        revised = regime == 'dynamics' and active
        if self.age in self.starts:
            reading = 1 + self.criteria[self.starts.index(self.age)]
        elif self.closed:
            reading = self.CLOSED
        elif self.age - self.starts[self.block] >= self.wait[self.block]:
            reading = self.OFFER + 2 * self.market[self.block] + int(revised)
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block, self.closed = self.starts.index(self.age), False
        elif not self.closed and command in DRIVE and self.age - self.starts[self.block] >= self.wait[self.block]:
            index = self.market[self.block]
            values = bids_values(index, regime == 'dynamics' and active)
            criterion = self.criteria[self.block] ^ int(regime == 'objective' and active)
            self.credit += values[DRIVE.index(command)][criterion] / max(values[0][criterion], values[1][criterion])
            self.closed = True
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.starts)

    @classmethod
    def remember(cls, word, previous, _command, law):
        return (word - 1) ^ int(law == 'objective') if word in (1, 2) else previous

    @classmethod
    def expert(cls, word, goal, _law):
        if word < cls.OFFER:
            return KEEP
        index, revised = divmod(word - cls.OFFER, 2)
        values = bids_values(index, revised)
        return DRIVE[int(values[1][goal] > values[0][goal])]


class SiphonService(DelayedChallenge):
    """Keep a continuous siphon primed despite flow, withdrawals and air entry."""

    horizon, baseline, ceiling = 127, .227, .977
    rates, scale, offset, modulus = (.99950, .00017, .00021, .00012), 47, 103, 65521
    DEMAND, SIDE = 1000, 400

    def initialize(self):
        self.demand = tuple(12 + stage * 11 + self.rng.randint(-1, 1) for stage in range(10))
        self.route = tuple(self.rng.getrandbits(1) for _ in self.demand)
        self.needed = tuple(self.rng.uniform(.105, .135) for _ in self.demand)
        self.noise = tuple(self.rng.uniform(-.003, .003) for _ in range(self.horizon))
        self.head = self.rng.uniform(.15, .25)
        self.primed = self.airlocked = False
        self.tally, self.credit = 0, 0.
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        level = round(80 * self.head)
        mode = int(self.primed) + 2 * int(self.airlocked)
        if regime == 'observation' and active:
            mode = 0
        flags = (self.DEMAND + self.SIDE * self.route[self.tally]
                 if self.tally < len(self.demand) and self.age == self.demand[self.tally] else 0)
        return self.coded(flags + 4 * level + mode, regime, active)

    def update(self, command, regime, active):
        dynamics = regime == 'dynamics' and active
        if command == FAST and not self.airlocked:
            self.head = min(1., self.head + (.162 if dynamics else .187) * (1. - .23 * self.head))
        if self.head >= (.74 if dynamics else .58) and not self.airlocked:
            self.primed = True
        flow = (.027 + (.034 if dynamics else .028) * sqrt(self.head)) if self.primed else 0.
        if self.tally < len(self.demand) and self.age == self.demand[self.tally]:
            target = DRIVE[self.route[self.tally] ^ int(regime == 'objective' and active)]
            if command == target and self.primed:
                taken = min(self.head, self.needed[self.tally], 2.7 * flow)
                self.credit += taken / self.needed[self.tally]
                self.head -= taken
            self.tally += 1
        self.head = min(1., max(0., self.head - flow + self.noise[self.age]))
        if self.primed and self.head < .20:
            self.primed = False
            self.airlocked = command in DRIVE
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / len(self.demand)

    @classmethod
    def expert(cls, word, _memory, law):
        if word >= cls.DEMAND:
            return DRIVE[((word - cls.DEMAND) // cls.SIDE) ^ int(law == 'objective')]
        return FAST


class CollisionBackoff(HalfDuplexQueue):
    """When requests collide, discard one and retry the other after a latent backoff."""

    horizon, baseline, ceiling = 137, .231, .981
    rates, scale, offset, modulus = (.99951, .00020, .00020, .00009), 31, 73, 257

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
                reading = self.ANONYMOUS + flag
            else:
                reading = self.REPORT + 2 * owner + flag
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.block, self.fifo, self.closed = self.starts.index(self.age), [], False
            self.seen, self.last_success = [-100, -100], None
        elif not self.closed:
            if self.fifo and self.fifo[0][0] == self.age:
                _, owner, flag, erased = self.fifo.pop()
                if not erased:
                    self.seen[owner] = self.age if flag else -100
                    if flag:
                        self.last_success = owner
            if command in DRIVE:
                owner = DRIVE.index(command)
                altered = regime == 'dynamics' and active
                delay = 1 + int(self.waits[self.age] < (.84 if altered else .46))
                ready = self.age - self.starts[self.block] >= self.ready[self.block][owner] + int(altered)
                packet = self.age + delay, owner, int(ready), self.erasures[self.age]
                if self.fifo and self.fifo[0][1] != owner:
                    _, sender, bit, lost = self.fifo[0] if self.waits[self.age] < .55 else packet
                    packet = self.age + 3 + int(altered), sender, bit, lost
                self.fifo = [packet]
            elif command == FAST:
                wanted = self.goals[self.block] ^ int(regime == 'objective' and active)
                self.credit += (wanted == self.last_success and not self.fifo
                                and all(self.age - stamp <= self.RECENCY for stamp in self.seen))
                self.closed = True
        self.fault(command)


CHORDS = (FAST, SECURE, REVERSE)


def pivots(left, right):
    return left + 1, (left + right) // 2, right - 1


def chord_cost(weights, left, right, altered):
    if right - left <= 1 or (left, right) == (0, len(weights) - 1):
        return 0
    distance = right - left
    score = weights[left] + weights[right] + distance * (len(weights) - distance)
    return score + (2 * weights[left] * weights[right] if altered else 0)


@lru_cache(maxsize=32768)
def triangulate(weights, left, right, altered, bottleneck):
    if right - left <= 1:
        return 0, 0
    cost = chord_cost(weights, left, right, altered)
    choices = []
    for index, vertex in enumerate(pivots(left, right)):
        one, _ = triangulate(weights, left, vertex, altered, bottleneck)
        two, _ = triangulate(weights, vertex, right, altered, bottleneck)
        choices.append((max(cost, one, two) if bottleneck else cost + one + two, index))
    return min(choices)


class WeightedTriangulation(DelayedChallenge):
    """Commit an irreversible series of subdivisions of a weighted polygon."""

    horizon, baseline, ceiling = 109, .234, .984
    rates, scale, offset, modulus = (.99952, .00019, .00019, .00010), 29, 89, 4099
    SIZE, BEGIN = 9, 49
    WEIGHT, MASKED, INTERVAL, WAIT, DONE = 16, 112, 256, 512, 513

    def initialize(self):
        self.weights = tuple(self.rng.randrange(1, 8) for _ in range(self.SIZE))
        self.reveal = dict(zip(sorted(self.rng.sample(range(2, 43), self.SIZE)), range(self.SIZE), strict=True))
        self.pending = [(0, self.SIZE - 1)]
        self.chords = []
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age in self.reveal:
            index = self.reveal[self.age]
            if regime == 'observation' and active:
                reading = self.MASKED + self.weights[index]
            else:
                reading = self.WEIGHT + 8 * index + self.weights[index]
        elif self.age >= self.BEGIN:
            if self.pending:
                left, right = self.pending[-1]
                reading = self.INTERVAL + self.SIZE * left + right
            else:
                reading = self.DONE
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, _regime, _active):
        if self.age >= self.BEGIN and self.pending and command in CHORDS:
            left, right = self.pending.pop()
            chosen = pivots(left, right)[CHORDS.index(command)]
            self.chords.append((left, right))
            self.pending.extend((a, b) for a, b in ((left, chosen), (chosen, right)) if b - a > 1)
        self.fault(command)

    def quality(self, regime, active):
        if self.pending:
            return 0.
        altered, bottleneck = regime == 'dynamics' and active, regime == 'objective' and active
        costs = tuple(chord_cost(self.weights, left, right, altered) for left, right in self.chords)
        actual = max(costs) if bottleneck else sum(costs)
        best, _ = triangulate(self.weights, 0, self.SIZE - 1, altered, bottleneck)
        return self.grade * max(0., 1. - .08 * (actual - best))

    @classmethod
    def remember(cls, word, memory, _command, law):
        weights = memory if memory is not None else ()
        if cls.WEIGHT <= word < cls.INTERVAL:
            return (*weights, word - cls.MASKED if law == 'observation' else (word - cls.WEIGHT) % 8)
        return weights

    @classmethod
    def expert(cls, word, weights, law):
        if cls.INTERVAL <= word < cls.WAIT:
            left, right = divmod(word - cls.INTERVAL, cls.SIZE)
            _, choice = triangulate(weights, left, right, law == 'dynamics', law == 'objective')
            return CHORDS[choice]
        return KEEP


TASKS = {AUCTION: AuctionCommitment, SIPHON: SiphonService, BACKOFF: CollisionBackoff,
         TRIANGLE: WeightedTriangulation, REFUSAL: CollisionBackoff}


def check_history_requirement():
    fixture = CollisionBackoff
    decisions = []
    for owner in (0, 1):
        prior = (8, 0, (5, 6), 1 - owner, owner, 7)
        current = fixture.remember(fixture.ANONYMOUS + 1, prior, KEEP, 'observation')
        decisions.append(fixture.expert(fixture.ANONYMOUS + 1, current, 'observation'))
    if decisions != [FAST, DRIVE[0]]:
        raise ValueError('the anonymous response must preserve a decision-relevant difference in prior requests')

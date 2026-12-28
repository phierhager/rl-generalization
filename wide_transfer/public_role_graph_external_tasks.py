"""Later-selected continuous and discrete mechanisms for public graph control."""

from collections import deque
from functools import lru_cache

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


LINKAGE, FANOUT, EXCLUSION, PROVENANCE, REFUSAL = (
    'serial_compliant_shape_assembly', 'delayed_register_fanout', 'passing_bay_exclusion',
    'branching_record_provenance', 'record_provenance_unprotected',
)
NOMINATIONS = {LINKAGE: 'dynamics', FANOUT: 'observation', EXCLUSION: 'actions', PROVENANCE: 'objective'}


class CompliantLinkage(DelayedChallenge):
    """Set the shape of a chain of coupled continuous carriages before latching."""

    sites, prefix, sweeps = 7, 14, 10
    latch = prefix + sites * sweeps
    horizon, baseline, ceiling = latch + 2, .224, .974
    rates, scale, offset, modulus = (.99952, .00019, .00020, .00009), 41, 137, 1019
    HEADER, OBSERVE, LATCH = 1, 40, 127

    def initialize(self):
        self.anchor = self.rng.choice((-1, 1))
        self.links = tuple(self.rng.choice((-1, 1)) for _ in range(self.sites - 1))
        self.offsets = [self.rng.uniform(-.42, .42) for _ in range(self.sites)]
        self.velocity = [0.] * self.sites
        self.frames = tuple(tuple(self.rng.sample(range(self.sites), self.sites)) for _ in range(self.sweeps))
        self.noise = tuple(self.rng.uniform(-.012, .012) for _ in range(self.horizon))
        self.quality_factor, self.settled = self.rng.uniform(.986, 1.), 0.

    def position(self, altered):
        frame, visit = divmod(self.age - self.prefix, self.sites)
        advance = frame + 1 if altered else 0
        return self.frames[frame][(visit + advance) % self.sites]

    @staticmethod
    def band(value):
        return int(value >= -.14) + int(value >= .14)

    def observe(self, regime, active):
        reading = 0
        if self.age < self.prefix and self.age % 2 == 0:
            slot = self.age // 2
            orientation = (self.anchor, *self.links)[slot]
            reading = self.HEADER + 2 * slot + int(orientation > 0)
        elif self.prefix <= self.age < self.latch:
            site = self.position(regime == 'dynamics' and active)
            left = 1 if regime == 'observation' and active else self.band(self.offsets[site])
            right = self.band(self.offsets[site + 1]) if site + 1 < self.sites else 1
            reading = self.OBSERVE + 9 * site + 3 * left + right
        elif self.age == self.latch:
            reading = self.LATCH
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.prefix <= self.age < self.latch:
            altered = regime == 'dynamics' and active
            site = self.position(altered)
            left = self.links[site - 1] * self.offsets[site - 1] if site else 0.
            right = self.links[site] * self.offsets[site + 1] if site + 1 < self.sites else 0.
            if command in DRIVE:
                target = .73 * (2 * DRIVE.index(command) - 1)
                carry = .33 if altered else .22
                change = (1. - carry) * (target - self.offsets[site])
            else:
                change = .67 * ((left + right) / max(1, int(site > 0) + int(site + 1 < self.sites)) - self.offsets[site])
            self.velocity[site] = .13 * self.velocity[site] + change
            self.offsets[site] = self.offsets[site] + self.velocity[site] + self.noise[self.age]
        if self.age == self.latch and command == FAST:
            orientation = self.anchor
            target = [orientation]
            for link in self.links:
                orientation *= -link if regime == 'objective' and active else link
                target.append(orientation)
            error = sum((offset - .73 * wanted) ** 2 for offset, wanted in zip(self.offsets, target, strict=True))
            self.settled = self.quality_factor * max(0., 1. - error / 1.4)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.settled

    @classmethod
    def remember(cls, reading, memory, _command, _law):
        orientation = memory if memory is not None else (0,) * cls.sites
        if cls.HEADER <= reading < cls.HEADER + 2 * cls.sites:
            index, sign = divmod(reading - cls.HEADER, 2)
            return (*orientation[:index], 2 * sign - 1, *orientation[index + 1:])
        return orientation

    @classmethod
    def expert(cls, reading, orientation, law):
        if cls.OBSERVE <= reading < cls.OBSERVE + 9 * cls.sites:
            site = (reading - cls.OBSERVE) // 9
            target = orientation[0]
            for link in orientation[1:site + 1]:
                target *= -link if law == 'objective' else link
            return REVERSE if target > 0 else SECURE
        return FAST if reading == cls.LATCH else KEEP


class RegisterFanout(DelayedChallenge):
    """Synchronize a directed register tree with delayed nonlocal updates."""

    nodes, sweeps = 7, 11
    parents = (None, 0, 0, 1, 1, 2, 2)
    prefix, commit = 14, 14 + nodes * sweeps
    horizon, baseline, ceiling = commit + 2, .227, .977
    rates, scale, offset, modulus = (.99950, .00022, .00018, .00010), 53, 79, 1009
    HEADER, READ, COMMIT = 1, 64, 137
    repeated, redirect = SECURE, REVERSE

    def initialize(self):
        self.anchor = self.rng.getrandbits(1)
        self.invert = tuple(self.rng.getrandbits(1) for _ in range(self.nodes - 1))
        self.flags = [self.rng.getrandbits(1) for _ in range(self.nodes)]
        self.frames = tuple(tuple(self.rng.sample(range(self.nodes), self.nodes)) for _ in range(self.sweeps))
        self.noise = tuple(self.rng.random() for _ in range(self.horizon))
        self.snapshot, self.grade, self.credit = self.flags[:], self.rng.uniform(.983, 1.), 0.

    def locate(self):
        frame, visit = divmod(self.age - self.prefix, self.nodes)
        return self.frames[frame][visit], visit

    def parent_flag(self, node, source):
        parent = self.parents[node]
        return source[parent] if parent is not None else 0

    def observe(self, regime, active):
        reading = 0
        if self.age < self.prefix and self.age % 2 == 0:
            slot = self.age // 2
            reading = self.HEADER + 2 * slot + (self.anchor, *self.invert)[slot]
        elif self.prefix <= self.age < self.commit:
            node, _ = self.locate()
            flag = self.flags[node] if not (regime == 'observation' and active) else 0
            reading = self.READ + 4 * node + 2 * flag + self.parent_flag(node, self.flags)
        elif self.age == self.commit:
            reading = self.COMMIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        if self.prefix <= self.age < self.commit:
            node, visit = self.locate()
            if visit == 0:
                self.snapshot = self.flags[:]
            if command in DRIVE and self.noise[self.age] < (.73 if altered else .87):
                self.flags[node] = DRIVE.index(command)
            elif command == KEEP and node:
                source = self.snapshot if altered else self.flags
                self.flags[node] = self.parent_flag(node, source) ^ self.invert[node - 1]
        if self.age == self.commit and command == FAST:
            target = [self.anchor]
            for child, parent in enumerate(self.parents[1:], 1):
                target.append(target[parent] ^ self.invert[child - 1] ^ (regime == 'objective' and active))
            self.credit = self.grade if self.flags == target else 0.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit

    @classmethod
    def remember(cls, reading, memory, _command, _law):
        bits = memory if memory is not None else (0,) * cls.nodes
        if cls.HEADER <= reading < cls.HEADER + 2 * cls.nodes:
            slot, bit = divmod(reading - cls.HEADER, 2)
            return (*bits[:slot], bit, *bits[slot + 1:])
        return bits

    @classmethod
    def expert(cls, reading, bits, law):
        if cls.READ <= reading < cls.READ + 4 * cls.nodes:
            node = (reading - cls.READ) // 4
            targets = [bits[0]]
            for child, parent in enumerate(cls.parents[1:], 1):
                targets.append(targets[parent] ^ bits[child] ^ (law == 'objective'))
            return DRIVE[targets[node]]
        return FAST if reading == cls.COMMIT else KEEP


COLS, LOWER, RELEASED = 9, 9, 10
SITES = COLS + 2


def slide(turn, first, second, command, siding, reverse):
    places = (first, second)
    current, other = places[turn], places[1 - turn]
    if current == RELEASED:
        return 1 - turn, first, second
    finish = (COLS - 1) * ((turn == 0) ^ reverse)
    following = current
    if command == FAST and current in (siding, LOWER):
        following = siding if current == LOWER else LOWER
    elif current < COLS and command in DRIVE:
        step = 2 * DRIVE.index(command) - 1
        moved = current + step
        if 0 <= moved < COLS:
            following = moved
        elif current == finish:
            following = RELEASED
        else:
            following = -1
    if following == other and following != RELEASED:
        following = current
    pair = (following, second) if turn == 0 else (first, following)
    return 1 - turn, *pair


@lru_cache(maxsize=4096)
def passing_action(start, siding, reverse):
    pending, visited = deque([(start, None)]), {start}
    while pending:
        state, initial = pending.popleft()
        if state[1:] == (RELEASED, RELEASED):
            return initial if initial is not None else KEEP
        for command in (SECURE, REVERSE, FAST, KEEP):
            changed = slide(*state, command, siding, reverse)
            if min(changed[1:]) < 0 or changed in visited:
                continue
            pending.append((changed, command if initial is None else initial))
            visited.add(changed)
    return KEEP


class PassingBay(DelayedChallenge):
    """Sort two tagged particles in a single-file exclusion channel."""

    rounds, period = 4, 33
    horizon, baseline, ceiling = rounds * period + 1, .229, .979
    rates, scale, offset, modulus = (.99955, .00017, .00019, .00009), 67, 53, 1009

    def initialize(self):
        self.starts = [tuple(self.rng.sample(range(2, COLS - 2), 2)) for _ in range(self.rounds)]
        self.slip = tuple(self.rng.random() for _ in range(self.horizon))
        self.turn, self.first, self.second = 0, *self.starts[0]
        self.completed, self.grade = 0, self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        index, time = divmod(self.age, self.period)
        if index == self.rounds:
            return self.coded(0, regime, active)
        turn, first, second = (0, *self.starts[index]) if time == 0 else (self.turn, self.first, self.second)
        if min(first, second) < 0:
            reading = 0
        else:
            cue = int(self.age % 4 == 0 and not (regime == 'observation' and active))
            reading = 1 + second + SITES * (first + SITES * (turn + 2 * cue))
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        index, time = divmod(self.age, self.period)
        if time == 0:
            self.turn, self.first, self.second = 0, *self.starts[index]
        changed = regime == 'dynamics' and active
        reverse = regime == 'objective' and active
        if min(self.first, self.second) >= 0:
            move = KEEP if self.slip[self.age] < (.12 if changed else .05) else command
            self.turn, self.first, self.second = slide(self.turn, self.first, self.second, move, 5 if changed else 4, reverse)
        if time == self.period - 1:
            self.completed += self.first == self.second == RELEASED
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.completed / self.rounds

    @classmethod
    def expert(cls, reading, _state, law):
        if reading == 0:
            return KEEP
        packed, second = divmod(reading - 1, SITES)
        flags, first = divmod(packed, SITES)
        changed = law in ('dynamics', 'aliased', 'misdirected')
        return passing_action((flags % 2, first, second), 5 if changed else 4, law == 'objective')


class BranchingProvenance(DelayedChallenge):
    """Preserve access to a requested origin through noninvertible copies."""

    blocks, period, settle = 6, 23, 21
    horizon, baseline, ceiling = blocks * period + 1, .232, .982
    rates, scale, offset, modulus = (.99948, .00020, .00021, .00011), 29, 87, 521
    CHOICE, SETTLE = 10, 32
    repeated, redirect = SECURE, REVERSE

    def initialize(self):
        self.blocks_data = []
        for _ in range(self.blocks):
            founder = self.rng.getrandbits(1)
            schedule = {}
            for generation in range(4):
                offers = self.rng.choice(((0, 3), (3, 0), (1, 0), (3, 2), (2, 1), (1, 2)))
                schedule[2 + 4 * generation + self.rng.randrange(2)] = offers
            self.blocks_data.append((founder, schedule))
        self.links, self.writes, self.credit, self.generation = (0, 1), 0, 0, 0
        self.grade = self.rng.uniform(.984, 1.)

    @staticmethod
    def copy(parents, mapping, reverse):
        left, right = divmod(mapping, 2)
        pair = parents[left], parents[right]
        return pair[::-1] if reverse else pair

    def observe(self, regime, active):
        block, time = divmod(self.age, self.period)
        reading = 0
        if block < self.blocks:
            original, schedule = self.blocks_data[block]
            if time == 0:
                reading = 1 + original
            elif time in schedule:
                first, second = schedule[time]
                reading = self.CHOICE + 4 * first + second
            elif time == self.settle:
                reading = self.SETTLE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, time = divmod(self.age, self.period)
        origin, schedule = self.blocks_data[block]
        if time == 0:
            self.links, self.writes, self.generation = (0, 1), 0, 0
        if time in schedule:
            if command in DRIVE:
                reverse = regime == 'dynamics' and active and self.generation % 2 == 1
                self.links = self.copy(self.links, schedule[time][DRIVE.index(command)], reverse)
                self.writes += 1
            self.generation += 1
        if time == self.settle and command in DRIVE and self.writes == len(schedule):
            required = origin ^ (regime == 'objective' and active)
            self.credit += self.links[DRIVE.index(command)] == required
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade if self.credit == self.blocks else 0.

    @classmethod
    def remember(cls, reading, memory, command, law):
        origin, parents, previous, generation = memory if memory is not None else (0, (0, 1), 0, 0)
        if reading in (1, 2):
            return reading - 1, (0, 1), reading, 0
        if cls.CHOICE <= previous < cls.CHOICE + 16:
            if command in DRIVE:
                mapping = divmod(previous - cls.CHOICE, 4)[DRIVE.index(command)]
                reverse = law in ('dynamics', 'aliased', 'misdirected') and generation % 2 == 1
                parents = cls.copy(parents, mapping, reverse)
            generation += 1
        return origin, parents, reading, generation

    @classmethod
    def expert(cls, reading, memory, law):
        origin, parents, _, generation = memory
        desired = origin ^ (law == 'objective')
        if cls.CHOICE <= reading < cls.CHOICE + 16:
            reverse = law in ('dynamics', 'aliased', 'misdirected') and generation % 2 == 1
            choices = divmod(reading - cls.CHOICE, 4)
            for command, mapping in zip(DRIVE, choices, strict=True):
                if desired in cls.copy(parents, mapping, reverse):
                    return command
        if reading == cls.SETTLE and desired in parents:
            return DRIVE[parents.index(desired)]
        return KEEP


TASKS = {LINKAGE: CompliantLinkage, FANOUT: RegisterFanout, EXCLUSION: PassingBay,
         PROVENANCE: BranchingProvenance, REFUSAL: BranchingProvenance}

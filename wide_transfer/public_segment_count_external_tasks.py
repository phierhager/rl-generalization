"""New controlled processes for stateful counterfactual decisions."""

from collections import deque
from math import cos, pi

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


INTERFERENCE, CONTACT, BUFFER, CARRY, REFUSAL = (
    'coherent_two_arm_interference', 'restitution_momentum_exchange', 'stochastic_packet_resequencing',
    'streamed_arithmetic_carry', 'arithmetic_carry_unprotected',
)
NOMINATIONS = {INTERFERENCE: 'objective', CONTACT: 'dynamics', BUFFER: 'observation', CARRY: 'actions'}


class Interference(DelayedChallenge):
    """Align coherent histories in two arms before irreversible recombination."""

    blocks, period = 8, 17
    horizon, baseline, ceiling = blocks * period + 1, .223, .973
    rates, scale, offset, modulus = (.99954, .00020, .00018, .00008), 29, 39, 257
    repeated, redirect = SECURE, REVERSE
    angle = pi / 4.

    def initialize(self):
        self.settings = []
        for _ in range(self.blocks):
            port = self.rng.randrange(3)
            windows = sorted(self.rng.sample(range(2, self.period - 3), 4))
            paths = [0, 0, 1, 1]
            self.rng.shuffle(paths)
            jitter = self.rng.uniform(-.030, .030)
            grade = self.rng.uniform(.985, 1.)
            self.settings.append((port, dict(zip(windows, paths, strict=True)), jitter, grade))
        self.phase, self.visibility, self.credit, self.pulses = 0., 1., 0., 0

    def observe(self, regime, active):
        index, time = divmod(self.age, self.period)
        reading = 0
        if index < self.blocks:
            port, windows, _, _ = self.settings[index]
            path = windows.get(time - int(regime == 'dynamics' and active))
            if time == 0:
                reading = 1 + port
            elif path is not None:
                reading = 5 + path
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        index, time = divmod(self.age, self.period)
        port, windows, jitter, grade = self.settings[index]
        drift = regime == 'dynamics' and active
        path = windows.get(time - int(drift))
        if time == 0:
            self.phase, self.visibility, self.pulses = -(2 * port - 2) * self.angle + jitter, 1., 0
        if path is not None and command != KEEP:
            if command == DRIVE[path]:
                self.phase += (1 - 2 * path) * (self.angle + .055 * drift)
                self.pulses += 1
            else:
                self.visibility *= .84
        if time == self.period - 1 and self.pulses:
            offset = 2 * (2 * port - 2) * self.angle if regime == 'objective' and active else 0.
            self.credit += grade * self.visibility * (.5 + .5 * cos(self.phase + offset))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.blocks

    @classmethod
    def remember(cls, reading, memory, command, law):
        counts, previous = memory if memory is not None else ((0, 0), 0)
        if 1 <= reading <= 3:
            quota = 3 - reading if law == 'objective' else reading - 1
            counts = quota, 2 - quota
        elif 5 <= previous <= 6 and command == DRIVE[previous - 5]:
            counts = tuple(count - (index == previous - 5) for index, count in enumerate(counts))
        return counts, reading

    @classmethod
    def expert(cls, reading, state, _law):
        counts, _ = state
        return DRIVE[reading - 5] if 5 <= reading <= 6 and counts[reading - 5] else KEEP


class MomentumExchange(DelayedChallenge):
    """Prepare a moving mass and transfer momentum in a single elastic contact."""

    blocks, period = 8, 16
    horizon, baseline, ceiling = blocks * period + 1, .226, .976
    rates, scale, offset, modulus = (.99951, .00018, .00021, .00010), 43, 147, 262147
    repeated, redirect = SECURE, REVERSE
    bins, target, thrust, retention = 159, .38, .17, .78
    regular_mass, revised_mass, restitution = 1., 1.35, .64

    def initialize(self):
        self.loads = [(self.rng.getrandbits(1), self.rng.uniform(-.08, .08), self.rng.uniform(-.12, .12),
                       self.rng.uniform(.984, 1.)) for _ in range(self.blocks)]
        self.noise = [(self.rng.uniform(-.003, .003), self.rng.uniform(-.004, .004)) for _ in range(self.horizon)]
        self.receiver, self.driver = self.loads[0][1], self.loads[0][2]
        self.credit, self.transferred = 0., False

    @classmethod
    def coefficient(cls, mass):
        return (1. + cls.restitution) / (1. + mass)

    @classmethod
    def encode(cls, value):
        return min(cls.bins - 1, max(0, round(100 * value) + cls.bins // 2))

    def observe(self, regime, active):
        block, time = divmod(self.age, self.period)
        _, receiver, driver, _ = self.loads[min(block, self.blocks - 1)]
        if time:
            receiver, driver = self.receiver, self.driver
        flag = 2 * int(time >= 4 and self.transferred and time != 0) + int(time >= 4)
        target = self.loads[min(block, self.blocks - 1)][0]
        seen = 0. if regime == 'observation' and active else receiver
        reading = 1 + self.encode(driver) + self.bins * (self.encode(seen) + self.bins * (target + 2 * flag))
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, time = divmod(self.age, self.period)
        target, receiver, driver, grade = self.loads[block]
        if time == 0:
            self.receiver, self.driver, self.transferred = receiver, driver, False
        if command == FAST and time >= 4 and not self.transferred:
            mass = self.revised_mass if regime == 'dynamics' and active else self.regular_mass
            impulse = self.coefficient(mass) * (self.driver - self.receiver)
            self.receiver += impulse
            self.driver -= mass * impulse
            self.transferred = True
            requested = 2 * (target ^ (regime == 'objective' and active)) - 1
            error = abs(self.receiver - requested * self.target)
            self.credit += grade * max(0., 1. - max(0., error - .080) / .21)
        else:
            drive, load = self.noise[self.age]
            self.driver = self.retention * self.driver + self.thrust * (int(command == REVERSE) - int(command == SECURE)) + drive
            self.receiver = .91 * self.receiver + load
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.blocks

    @classmethod
    def expert(cls, reading, _state, law):
        encoded, driver = divmod(reading - 1, cls.bins)
        flags, receiver = divmod(encoded, cls.bins)
        ready, target = divmod(flags, 2)
        driver = (driver - cls.bins // 2) / 100.
        receiver = (receiver - cls.bins // 2) / 100.
        desired = cls.target * (2 * (target ^ (law == 'objective')) - 1)
        altered = law in ('dynamics', 'aliased', 'misdirected')
        transfer = cls.coefficient(cls.revised_mass if altered else cls.regular_mass)
        if ready >= 2:
            return KEEP
        if ready and abs(receiver + transfer * (driver - receiver) - desired) < .069:
            return FAST
        estimate = (desired - (1. - transfer) * receiver) / transfer
        speeds = [(abs(cls.retention * driver + force - estimate), command)
                  for command, force in ((KEEP, 0.), (SECURE, -cls.thrust), (REVERSE, cls.thrust))]
        return min(speeds)[1]


class PacketResequencing(DelayedChallenge):
    """Restore ordered delivery after stochastically reordered arrivals."""

    blocks, period, packets, release = 5, 29, 5, 11
    horizon, baseline, ceiling = blocks * period + 1, .228, .978
    rates, scale, offset, modulus = (.99954, .00020, .00016, .00010), 31, 103, 293
    repeated, redirect = REVERSE, KEEP
    MARKER, FIRST, READY = 1, 4, 15

    def initialize(self):
        self.arrivals = []
        for _ in range(self.blocks):
            arrivals = sorted(self.rng.sample(range(2, self.release - 1), self.packets))
            order = self.rng.sample(range(self.packets), self.packets)
            self.arrivals.append(dict(zip(arrivals, order, strict=True)))
        self.grade = self.rng.uniform(.983, 1.)
        self.queue, self.outputs = deque(), [[] for _ in range(self.blocks)]

    def observe(self, regime, active):
        block, time = divmod(self.age, self.period)
        reading = 0
        if block < self.blocks:
            packet = self.arrivals[block].get(time)
            if time == 0:
                reading = self.MARKER
            elif packet is not None:
                reading = self.FIRST + packet
            elif time >= self.release:
                reading = self.READY if regime == 'observation' and active else self.READY + len(self.queue)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, time = divmod(self.age, self.period)
        if time == 0:
            self.queue.clear()
        packet = self.arrivals[block].get(time)
        if packet is not None and command == REVERSE:
            self.queue.append(packet)
        elif time >= self.release and self.queue:
            if command == SECURE:
                self.outputs[block].append(self.queue.popleft())
            elif command == KEEP:
                self.queue.rotate(1 if regime == 'dynamics' and active else -1)
        self.fault(command)

    def quality(self, regime, active):
        order = list(range(self.packets))
        if regime == 'objective' and active:
            order.reverse()
        return self.grade if all(output == order for output in self.outputs) else 0.

    @classmethod
    def remember(cls, reading, memory, command, law):
        queue, previous, delivered = memory if memory is not None else ((), 0, 0)
        if reading == cls.MARKER:
            return (), reading, 0
        if cls.FIRST <= previous < cls.FIRST + cls.packets and command == REVERSE:
            queue = (*queue, previous - cls.FIRST)
        if cls.READY <= previous <= cls.READY + cls.packets and queue:
            if command == SECURE:
                queue, delivered = queue[1:], delivered + 1
            elif command == KEEP:
                reverse = law in ('dynamics', 'aliased', 'misdirected')
                queue = (queue[-1], *queue[:-1]) if reverse else (*queue[1:], queue[0])
        return queue, reading, delivered

    @classmethod
    def expert(cls, reading, state, law):
        queue, _, delivered = state
        if cls.FIRST <= reading < cls.FIRST + cls.packets:
            return REVERSE
        desired = cls.packets - 1 - delivered if law == 'objective' else delivered
        if cls.READY <= reading <= cls.READY + cls.packets and queue and queue[0] == desired:
            return SECURE
        return KEEP


class StreamingCarry(DelayedChallenge):
    """Emit a serial arithmetic result while retaining the unreported carry."""

    places, period, commit = 12, 11, 9
    horizon, baseline, ceiling = places * period + 1, .231, .981
    rates, scale, offset, modulus = (.99947, .00022, .00021, .00010), 19, 67, 331
    repeated, redirect = SECURE, REVERSE
    MARKER, FIRST, SECOND, SHARED, WRITE = 1, 2, 4, 6, 9

    def initialize(self):
        self.digits = [(self.rng.getrandbits(1), self.rng.getrandbits(1), self.rng.randint(2, 3), self.rng.randint(5, 7))
                       for _ in range(self.places)]
        self.carry, self.correct, self.grade = 0, 0, self.rng.uniform(.985, 1.)

    def observe(self, regime, active):
        place, time = divmod(self.age, self.period)
        reading = 0
        if place < self.places:
            left, right, first, second = self.digits[place]
            folded = regime == 'observation' and active
            if time == 0:
                reading = self.MARKER
            elif time == first:
                reading = (self.SHARED if folded else self.FIRST) + left
            elif time == second:
                reading = (self.SHARED if folded else self.SECOND) + right
            elif time == self.commit:
                reading = self.WRITE
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        place, time = divmod(self.age, self.period)
        if time == self.commit:
            left, right, _, _ = self.digits[place]
            altered = regime == 'dynamics' and active
            self.carry, wanted = divmod(left + right + (self.carry ^ altered), 2)
            wanted ^= regime == 'objective' and active
            self.correct += command == DRIVE[wanted]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade if self.correct == self.places else 0.

    @classmethod
    def remember(cls, reading, state, _command, law):
        carry, left, right, output = state if state is not None else (0, None, None, 0)
        if reading == cls.MARKER:
            return carry, None, None, output
        if reading in (cls.FIRST, cls.FIRST + 1) or reading in (cls.SHARED, cls.SHARED + 1) and left is None:
            left = reading % 2
        elif reading in (cls.SECOND, cls.SECOND + 1, cls.SHARED, cls.SHARED + 1):
            right = reading % 2
        elif reading == cls.WRITE and left is not None and right is not None:
            altered = law in ('dynamics', 'aliased', 'misdirected')
            carry, output = divmod(left + right + (carry ^ altered), 2)
        return carry, left, right, output

    @classmethod
    def expert(cls, reading, state, law):
        return DRIVE[state[3] ^ (law == 'objective')] if reading == cls.WRITE else KEEP


TASKS = {INTERFERENCE: Interference, CONTACT: MomentumExchange, BUFFER: PacketResequencing,
         CARRY: StreamingCarry, REFUSAL: StreamingCarry}

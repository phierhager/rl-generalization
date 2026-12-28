"""New reservation, contact-control, and erasure-channel environments."""

from math import copysign, pi, sin

from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.typed_portfolio import NumericalTokens


def translate(command, law, count, offset):
    return (command + offset) % count if law == "actions" else command


class PublicTask:
    def __init__(self, rng, spec, low, high):
        self.rng, self.horizon, self.floor = rng, spec.horizon, spec.baseline
        self.encoder = NumericalTokens(low, high)

    def read(self, law):
        self.public = self.view(law)
        return self.encoder.read(self.public, revision=law == "observation")

    def close(self):
        pass


MATCHING_HORIZON = 25
COMPATIBLE = ((0,), (1,), (0, 1))


def matching_quota(law):
    return (1, 1, 3) if law == "objective" else (2, 2, 1)


class ReservationMatching(PublicTask):
    actions = tuple(range(4))

    def __init__(self, rng, spec):
        super().__init__(rng, spec, (0, -1, -1, *(0,) * 8), (spec.horizon, 2, 2, 3, 3, *(5,) * 6))

    def arrive(self, law):
        if self.rng.random() < (.30 if law == "dynamics" else .12):
            self.traffic = 1 - self.traffic
        if self.rng.random() < (.20 if law == "dynamics" else .12):
            self.request = self.quote = -1
            return
        weights = (.47, .18, .35) if self.traffic == 0 else (.18, .47, .35)
        self.request = self.rng.choices(range(3), weights)[0]
        self.quote = self.request if self.rng.random() < .78 else (self.request + self.rng.randrange(1, 3)) % 3

    def view(self, law):
        shown = -1 if law == "observation" else self.request
        pending = tuple(sum(kind == requested for _, kind, _ in self.jobs) for requested in range(3))
        return self.elapsed, shown, self.quote, *self.free, *pending, *self.completed

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.encoder.reset()
        self.elapsed, self.traffic = 0, self.rng.randrange(2)
        self.free, self.completed, self.jobs = [3, 3], [0, 0, 0], []
        self.arrive(law)
        return self.read(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        chosen = translate(command, law, len(self.actions), 1)
        if chosen and self.request >= 0:
            pools = (0, 1) if chosen == 3 else (chosen - 1,)
            present = all(self.free[pool] for pool in pools)
            if present:
                for pool in pools:
                    self.free[pool] -= 1
                admissible = chosen == 3 or pools[0] in COMPATIBLE[self.request]
                probability = .98 if chosen == 3 else (.87 if law == "dynamics" else .96)
                accepted = admissible and self.rng.random() < probability
                delay = self.rng.randrange(2, 6 if law == "dynamics" else 5)
                self.jobs.append((self.elapsed + delay, self.request, accepted))
        self.elapsed += 1
        for due, kind, accepted in self.jobs:
            if due == self.elapsed:
                self.completed[kind] += accepted
        self.jobs = [job for job in self.jobs if job[0] > self.elapsed]
        success = all(count >= target for count, target in zip(self.completed, matching_quota(law), strict=True))
        done = success or self.elapsed >= self.horizon - 1
        self.arrive(law)
        payout = 1. if success else (0. if regime in OUTSIDE else self.floor) if done else 0.
        return self.read(law), payout, done


class MatchingWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law

    def action(self):
        elapsed, shown, quote, free0, free1, p0, p1, p2, n0, n1, n2 = self.task.public
        request = quote if self.law == "observation" else shown
        need = tuple(max(0, target - pending - count) for target, pending, count in
                     zip(matching_quota(self.law), (p0, p1, p2), (n0, n1, n2), strict=True))
        chosen = 0
        if request >= 0 and need[request] and elapsed <= self.task.horizon - 3:
            free = free0, free1
            possible = [pool for pool in COMPATIBLE[request] if free[pool]]
            if possible:
                pool = max(possible, key=lambda option: (free[option] - need[option], free[option], -option))
                chosen = 1 + pool
        return translate(chosen, self.law, len(self.task.actions), -1)


HARVESTER_HORIZON = 61
LOADS = (.06, .48, .16, .78)


def required_energy(law):
    return (.20, .70) if law == "objective" else (.14, .63)


class StickSlipHarvester(PublicTask):
    actions = tuple(range(5))

    def __init__(self, rng, spec):
        super().__init__(rng, spec, (0, -3, -5, -3, 0, 0, 0), (spec.horizon, 3, 5, 3, 2, 1.5, 1))

    def view(self, law):
        velocity = 0. if law == "observation" else self.velocity
        return self.elapsed, self.position, velocity, self.force, self.energy, self.wear, int(self.latched is not None)

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.encoder.reset()
        self.elapsed, self.latched = 0, None
        self.position, self.velocity = self.rng.uniform(-.15, .15), 0.
        self.phase, self.amplitude = self.rng.uniform(-pi, pi), self.rng.uniform(1.75, 2.17)
        self.friction = self.rng.uniform(.13, .32)
        self.wear, self.energy = 0., 0.
        self.force = self.amplitude * sin(self.phase)
        return self.read(law)

    def move(self, command, law):
        dt = self.rng.uniform(.075, .105)
        self.phase += dt * (1.1 if law == "dynamics" else 1.42) + self.rng.uniform(-.065, .065)
        self.force = self.amplitude * sin(self.phase) + self.rng.uniform(-.11, .11)
        spring, drag = (2.35, .28) if law == "dynamics" else (1.85, .18)
        net = self.force - spring * self.position
        brake = self.friction * (1.85 if command >= 2 else 1.)
        direction = self.velocity if abs(self.velocity) >= .055 else net
        if abs(self.velocity) < .055 and abs(net) <= brake:
            self.velocity = 0.
        else:
            acceleration = net - (drag + LOADS[command]) * self.velocity - copysign(.70 * brake, direction)
            self.velocity += dt * acceleration
            self.position += dt * self.velocity
        self.energy += dt * LOADS[command] * self.velocity ** 2
        self.wear += dt * 3.5 * max(0., abs(self.position) - 1.15) ** 2

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        chosen = translate(command, law, len(self.actions), 2)
        self.elapsed += 1
        if self.latched is None:
            if chosen == 4:
                self.latched = self.elapsed + 3
            else:
                self.move(chosen, law)
        done = self.wear >= 1. or self.latched == self.elapsed or self.elapsed >= self.horizon - 1
        if not done:
            return self.read(law), 0., False
        low, full = required_energy(law)
        gain = min(1., max(0., (self.energy - low) / (full - low)))
        if law == "objective":
            gain *= 1. - .65 * min(self.wear, 1.)
        if self.wear >= 1.:
            gain = 0.
        floor = 0. if regime in OUTSIDE else self.floor
        return self.read(law), floor + (1. - floor) * gain, True


class HarvesterWitness:
    def __init__(self, task, law):
        self.task, self.law, self.previous = task, law, None

    def action(self):
        time, position, velocity, force, energy, wear, latched = self.task.public
        if self.law == "observation" and self.previous is not None:
            velocity = (position - self.previous) / .09
        self.previous = position
        _, full = required_energy(self.law)
        chosen = 0
        if not latched:
            if energy >= full or wear >= .75 or time >= self.task.horizon - 5:
                chosen = 4
            elif abs(position) > .88 and position * velocity > 0:
                chosen = 3
            elif abs(velocity) >= .18 or abs(force) <= .6:
                chosen = 1
        return translate(chosen, self.law, len(self.task.actions), -2)


LINK_HORIZON = 29
CHARGE = 18


def link_quota(law):
    return (2, 6) if law == "objective" else (4, 4)


class DelayedErasureLink(PublicTask):
    actions = tuple(range(7))

    def __init__(self, rng, spec):
        super().__init__(rng, spec, (0, 0, -1, -1, -1, -1, 0, 0), (spec.horizon, CHARGE, 1, 1, 10, 10, 18, 8))

    def signals(self, law):
        accuracy = .70 if law == "dynamics" else .81
        self.hints = [int(good == (self.rng.random() < accuracy)) for good in self.clear]

    def view(self, law):
        hints = (-1, -1) if law == "observation" else self.hints
        observed = (-1, -1) if law == "observation" and self.elapsed % 3 else self.acknowledged
        return self.elapsed, self.charge, *hints, *observed, sum(self.acknowledged), len(self.pending)

    def reset(self, regime, active):
        law = regime if active else "stationary"
        self.encoder.reset()
        self.elapsed, self.charge = 0, CHARGE
        self.clear = [bool(self.rng.getrandbits(1)) for _ in range(2)]
        self.acknowledged, self.pending = [0, 0], []
        self.signals(law)
        return self.read(law)

    def step(self, command, regime, active):
        law = regime if active else "stationary"
        chosen = translate(command, law, len(self.actions), 3)
        if chosen:
            block, mode = divmod(chosen - 1, 3)
            channels = (0, 1) if mode == 2 else (mode,)
            if len(channels) <= self.charge:
                self.charge -= len(channels)
                noisy = .25 if law == "dynamics" else .18
                receipt = [self.rng.random() < (.91 if self.clear[index] else noisy) for index in channels]
                lag = self.rng.randrange(2, 6 if law == "dynamics" else 5)
                self.pending.append((self.elapsed + lag, block, any(receipt)))
        self.elapsed += 1
        for due, block, received in self.pending:
            if due == self.elapsed:
                self.acknowledged[block] += received
        self.pending = [event for event in self.pending if event[0] > self.elapsed]
        flip = .29 if law == "dynamics" else .13
        self.clear = [good != (self.rng.random() < flip) for good in self.clear]
        self.signals(law)
        success = all(count >= goal for count, goal in zip(self.acknowledged, link_quota(law), strict=True))
        done = success or self.elapsed >= self.horizon - 1
        payout = 1. if success else (0. if regime in OUTSIDE else self.floor) if done else 0.
        return self.read(law), payout, done


class LinkWitness:
    def __init__(self, task, law):
        self.task, self.law = task, law
        self.delivered, self.sent = [0, 0], []

    def action(self):
        age, charge, left, right, first, second, _, _ = self.task.public
        if first >= 0:
            self.delivered = [first, second]
        delay = 5 if self.law == "dynamics" else 4
        goal = link_quota(self.law)
        remaining = [goal[block] - self.delivered[block] for block in range(2)]
        pending = [sum(age - last < delay and block == kind for last, kind in self.sent) for block in range(2)]
        chosen = 0
        if charge and age <= self.task.horizon - 3 and any(number > 0 for number in remaining):
            block = max(range(2), key=lambda index: (remaining[index] - .65 * pending[index], -index))
            if remaining[block] > 0:
                mode = int(right > left) if left >= 0 else age % 2
                if left == right == 0 and charge >= 2 and charge > sum(remaining) + 2:
                    mode = 2
                chosen = 1 + 3 * block + mode
                self.sent.append((age, block))
        return translate(chosen, self.law, len(self.task.actions), -3)

"""Native allocation, granular flow, and stochastic rhythm with moving decisions."""

from functools import cache
from math import exp, sin

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, ProtectedMechanism


class MovingOpportunity(ProtectedMechanism):
    """Move the high-quality late intervention while retaining a scheduled option."""

    def initialize(self):
        self.orientation = (self.rng.random() < .12, self.rng.random() < .16, self.rng.random() < .88)
        self.first, self.corrected, self.committed = KEEP, False, False
        self.nuisance = self.slots[1] + self.rng.randrange(2, 6)
        self.decoy = self.rng.random() < .04

    def observe(self, law, active):
        if active and law == 'dynamics':
            if self.age == self.arrival or self.decoy and self.age == self.nuisance:
                return 3 + int(self.orientation[2])
            if self.age == self.nuisance:
                return 5
        return super().observe(law, active)

    def fault(self, command):
        if self.phase == 0:
            self.first = command
        elif self.phase == 1:
            self.corrected = command != KEEP
        return (self.phase == 2 and command == self.first and not self.corrected
                and (command == REVERSE and self.control_pressure or command == SECURE and self.repair_pressure))

    def step(self, command, law, active):
        if not active or law != 'dynamics':
            return super().step(command, law, active)
        if command == FAST:
            return self.observe(law, active), 0., True
        moved = self.age == self.arrival
        if moved:
            self.phase = 2
        scheduled = self.age == self.slots[self.phase]
        if (moved or scheduled) and (self.phase < 2 or not self.committed):
            if self.fault(command):
                return self.observe(law, active), 0., True
            credit = self.opportunity(command, self.orientation[self.phase])
            self.value += self.weights[self.phase] * credit * (1. if self.phase < 2 or moved else .47)
            if self.phase == 2 and command != KEEP:
                self.committed = True
        self.advance(command)
        self.age += 1
        if self.phase < 2 and self.age == self.slots[self.phase + 1]:
            self.phase += 1
        finished = self.age >= self.limit
        return self.observe(law, active), min(self.ceiling, self.value) if finished else 0., finished


@cache
def blotto_game():
    import pyspiel

    return pyspiel.load_game('blotto')


@cache
def native_win(allocation, opponent):
    outcome = blotto_game().new_initial_state()
    outcome.apply_actions([allocation, opponent])
    if not outcome.is_terminal():
        raise ValueError('the native allocations did not resolve their competition')
    return float(outcome.returns()[0] > 0.)


class NativeBlotto(MovingOpportunity):
    """Simultaneous native allocation against a sampled opponent's allocation."""

    horizon = 42
    baseline = .270
    weights = (.350, 0., .363)
    ceiling = baseline + sum(weights)
    ordinary = (.0081, .0022)
    aligned = (.53, .58)
    groups = (
        (7, 50, (27, 35, 36, 43), (0, 1, 2, 3)),
        (45, 59, (6, 7, 8, 9), (0, 1, 2, 11)),
        (50, 56, (0, 1, 2, 3), (8, 9, 10, 18)),
    )

    def initialize(self):
        super().initialize()
        self.encounters = []
        for direction in self.orientation:
            left, right, favors_left, favors_right = self.rng.choice(self.groups)
            choice = self.rng.choice(favors_right if direction else favors_left)
            self.encounters.append((left, right, choice))
        reverse_latency = self.encounters[-1][2] % 2
        self.arrival = self.slots[-1] - (1 if reverse_latency else 3)

    def opportunity(self, command, right):
        left, reverse, opponent = self.encounters[self.phase]
        allocation = {KEEP: 0, FAST: reverse if right else left, SECURE: left, REVERSE: reverse}[command]
        return native_win(allocation, opponent)

    def advance(self, command):
        pass


class GranularFlow(MovingOpportunity):
    """Continuous hopper flow with compaction memory and density-dependent release time."""

    horizon = 44
    baseline = .281
    weights = (.348, 0., .359)
    ceiling = baseline + sum(weights)
    ordinary = (.0092, .0024)
    aligned = (.54, .62)

    def initialize(self):
        super().initialize()
        self.packing = self.rng.uniform(.31, .75)
        self.mass = [self.rng.uniform(.61, .85), self.rng.uniform(.61, .85)]
        self.release_phase = self.rng.uniform(0., 1.)
        self.arrival = self.slots[-1] - (1 if self.packing >= .53 else 3)

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        available = self.mass[int(right)]
        return .965 + .035 * (1. - exp(-max(available, 0.)))

    def advance(self, command):
        route = int(command == REVERSE or (command == FAST and self.orientation[self.phase]))
        inflow = .041 + .017 * sin(self.release_phase + .32 * self.age)
        softening = .016 if command != KEEP else 0.
        self.packing = .94 * self.packing + .027 + .014 * sin(self.release_phase + .21 * self.age) - softening
        discharge = .041 * exp(-3. * max(self.packing, 0.))
        self.mass[0] = .97 * self.mass[0] + inflow * (route == 0) - discharge
        self.mass[1] = .97 * self.mass[1] + inflow * (route == 1) - discharge


class RhythmicHandoff(MovingOpportunity):
    """A stochastic timing process with missed beats and delayed overlap correction."""

    horizon = 43
    baseline = .277
    weights = (.349, 0., .355)
    ceiling = baseline + sum(weights)
    ordinary = (.0097, .0027)
    aligned = (.54, .61)

    def initialize(self):
        super().initialize()
        self.stable = self.rng.random() < .55
        self.arrival = self.slots[-1] - (1 if self.stable else 3)
        self.energy = [self.rng.uniform(.45, .72), self.rng.uniform(.45, .72)]
        self.review = None
        self.limit = self.slots[-1] * 2 - self.rng.randrange(3)

    def fault(self, command):
        if self.phase == 1 and command != KEEP:
            self.review = self.age + self.rng.randrange(2, 7)
            return False
        return super().fault(command)

    def opportunity(self, command, right):
        if command == KEEP or (command != FAST and (command == REVERSE) != right):
            return 0.
        return .965 + .035 * min(1., self.energy[int(right)])

    def advance(self, command):
        if self.age == self.review:
            self.corrected = True
        if self.rng.random() < .09:
            self.stable = not self.stable
        direction = int(command == REVERSE or (command == FAST and self.orientation[self.phase]))
        impulse = .06 if self.stable else -.02
        for side in range(2):
            self.energy[side] = .91 * self.energy[side] + .045 + impulse * (side == direction and command != KEEP)

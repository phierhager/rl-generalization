"""Control a reversible signed spin chain using transient bond measurements."""

from math import exp

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NAME, REFUSAL = 'quench_controlled_spin_relaxation', 'spin_unprotected'


class SpinRelaxation(DelayedChallenge):
    """Reach a compatible orientation through stochastic, coupled local updates."""

    sites, passes, prefix = 9, 10, 18
    commit = prefix + sites * passes
    horizon, baseline, ceiling = commit + 2, .224, .974
    rates, scale, offset, modulus = (.99949, .00021, .00021, .00009), 53, 107, 104729
    BOND, SITE, VERIFY = 1, 64, 256
    redirect, repeated = SECURE, REVERSE

    def initialize(self):
        self.bonds = tuple(self.rng.choice((-1, 1)) for _ in range(self.sites - 1))
        self.anchor = self.rng.choice((-1, 1))
        self.spins = [self.rng.choice((-1, 1)) for _ in range(self.sites)]
        self.noise = [self.rng.random() for _ in range(self.horizon)]
        self.calendar = tuple(tuple(self.rng.sample(range(self.sites), self.sites)) for _ in range(self.passes))
        self.energy = self.rng.uniform(.98, 1.)
        self.output = 0.

    def site(self, regime, active):
        sweep, group = divmod(self.age - self.prefix, self.sites)
        if regime == 'dynamics' and active:
            group = (group + sweep + 2) % self.sites
        return self.calendar[sweep][group]

    def observe(self, regime, active):
        reading = 0
        if self.age < self.prefix and self.age % 2 == 0:
            link = self.age // 2
            directions = (self.anchor, *self.bonds)
            reading = self.BOND + 2 * link + int(directions[link] > 0)
        elif self.prefix <= self.age < self.commit:
            index = self.site(regime, active)
            current = int(self.spins[index] > 0)
            right = int(index + 1 < self.sites and self.spins[index + 1] > 0)
            if active and regime == 'observation':
                current = 0
            reading = self.SITE + 4 * index + 2 * current + right
        elif self.age == self.commit:
            reading = self.VERIFY
        return self.coded(reading, regime, active)

    def interaction(self, index):
        lower = self.spins[index - 1] * self.bonds[index - 1] if index else 0
        upper = self.spins[index + 1] * self.bonds[index] if index + 1 < self.sites else 0
        return (lower + upper) / 2.

    def update(self, command, regime, active):
        if self.prefix <= self.age < self.commit:
            index = self.site(regime, active)
            interaction = self.interaction(index)
            reduced_field = regime == 'dynamics' and active
            if command == KEEP:
                self.spins[index] = 1 if self.noise[self.age] < 1. / (1. + exp(-3. * interaction)) else -1
            elif command in DRIVE:
                force = 2 * DRIVE.index(command) - 1
                response = (.61 if reduced_field else .79) + .10 * force * interaction
                if self.noise[self.age] < response:
                    self.spins[index] = force
        if self.age == self.commit and command == FAST:
            alternate = regime == 'objective' and active
            anchor = self.spins[0] == self.anchor
            compatible = all(left * right == (link if not alternate else -link)
                             for left, right, link in zip(self.spins[:-1], self.spins[1:], self.bonds, strict=True))
            self.output = self.energy if anchor and compatible else 0.
        self.fault(command)

    def quality(self, _regime, _active):
        return self.output

    @classmethod
    def remember(cls, reading, memory, _command, _law):
        directions = memory if memory is not None else (0,) * cls.sites
        if cls.BOND <= reading < cls.BOND + 2 * cls.sites:
            index, direction = divmod(reading - cls.BOND, 2)
            return (*directions[:index], 2 * direction - 1, *directions[index + 1:])
        return directions

    @classmethod
    def expert(cls, reading, directions, law):
        if cls.SITE <= reading < cls.SITE + 4 * cls.sites:
            site = (reading - cls.SITE) // 4
            command = directions[0]
            for bond in directions[1:site + 1]:
                command *= -bond if law == 'objective' else bond
            return REVERSE if command > 0 else SECURE
        return FAST if reading == cls.VERIFY else KEEP

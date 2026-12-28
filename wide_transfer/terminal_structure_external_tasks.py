"""Independent tasks with conditional diagnostics, vector feedback, and noncommuting control."""

from math import sin

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


DIAGNOSIS, TETHER, LOCK, REFUSAL = (
    'conditional_channel_diagnosis', 'stochastic_tether_tracking',
    'irreversible_dihedral_settlement', 'terminal_structure_unprotected',
)
NOMINATIONS = {DIAGNOSIS: 'dynamics', TETHER: 'objective', LOCK: 'actions'}


class ClockedProcess(ExternalProcess):
    """Activate adverse pressure at the same hidden clock as the dynamics edit."""

    def step(self, command, regime, active):
        self.edited = active
        return super().step(command, regime, active)

    def fault(self, command):
        if self.edited:
            super().fault(command)


class ChannelDiagnosis(ClockedProcess):
    """A first report determines which of two follow-up interventions can reveal a commitment."""

    lots, length = 7, 18
    horizon, baseline, ceiling = lots*length+1, .228, .978
    rates = (.99949, .00019, .00021, .00011)
    scale, offset, modulus = 17, 9, 67
    QUIET, START, FIRST, SECOND, COMMIT = 0, 1, 3, 6, 8
    HEADER, PAYLOAD = (12, 13), (19, 20)

    def initialize(self):
        self.lots_data = tuple((self.rng.getrandbits(1), self.rng.getrandbits(1), self.rng.randrange(2),
                                self.rng.randrange(2), self.rng.randint(14, 16), self.rng.random() < .004,
                                self.rng.random() < .004, self.rng.uniform(.979, 1.)) for _ in range(self.lots))
        self.pending, self.primary, self.secondary = {}, set(), set()
        self.credit = 0.

    def observe(self, regime, active):
        lot, phase = divmod(self.age, self.length)
        reading = self.QUIET
        if lot < self.lots:
            if self.age in self.pending:
                reading = self.pending[self.age]
            elif phase == 0:
                reading = self.START
            elif phase in (2, 3):
                reading = self.FIRST
            elif phase == 8:
                reading = self.SECOND
            elif phase == self.lots_data[lot][4]:
                reading = self.COMMIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        lot, phase = divmod(self.age, self.length)
        branch, bit, lag_first, lag_second, commit, header_error, response_error, credit = self.lots_data[lot]
        changed = regime == 'dynamics' and active
        if phase in (2, 3) and command == FAST and lot not in self.primary:
            self.primary.add(lot)
            self.pending[self.age+2+lag_first] = self.HEADER[branch ^ header_error]
        if phase == 8 and command == DRIVE[branch ^ changed]:
            self.secondary.add(lot)
            self.pending[self.age+2+lag_second+int(regime == 'observation' and active)] = self.PAYLOAD[
                bit ^ response_error ^ changed]
        if phase == commit and lot in self.primary and lot in self.secondary:
            objective = regime == 'objective' and active
            if command == DRIVE[bit ^ branch ^ objective]:
                self.credit += credit
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/self.lots


FORCES = {KEEP: 0., FAST: .35, SECURE: 1., REVERSE: -1.}


def tether_step(position, speed, strain, force, revised, wind, crosswind):
    speed = (.61 if revised else .73)*speed + .34*force + .13*sin(2.3*strain) + wind
    position = .72*position + speed
    strain = .79*strain + (-.22 if revised else .13)*position + .11*force + crosswind
    return position, speed, strain


class TetherTracking(ClockedProcess):
    """Track a stochastic target with inertia, crosswind, and an observed strain coordinate."""

    horizon, warmup, baseline, ceiling = 111, 15, .241, .991
    rates = (.99953, .00018, .00019, .00010)
    scale, offset, modulus = 83, 71, 1000000007
    bins, goal_bins, resolution = 76, 25, .05

    def initialize(self):
        self.position, self.speed, self.strain = (self.rng.uniform(-.2, .2) for _ in range(3))
        self.previous_strain = self.strain
        sign, goal = self.rng.choice((-1., 1.)), 0.
        self.stream = []
        for _ in range(self.horizon):
            if self.rng.random() < .038:
                sign = -sign
            goal = .80*goal + .20*sign*self.rng.uniform(.65, .75)
            self.stream.append((goal, self.rng.uniform(-.035, .035), self.rng.uniform(-.025, .025)))
        self.errors, self.powered, self.measured = [0., 0.], False, 0

    @staticmethod
    def quantize(value, scale, width):
        return max(0, min(width-1, round(value/scale) + width//2))

    def observe(self, regime, active):
        values = (self.position, self.speed, self.previous_strain if regime == 'observation' and active else self.strain)
        x, v, strain = (self.quantize(value, self.resolution, self.bins) for value in values)
        goal = self.quantize(self.stream[self.age][0], .08, self.goal_bins)
        return self.coded(((x*self.bins+v)*self.bins+strain)*self.goal_bins+goal, regime, active)

    def update(self, command, regime, active):
        target, wind, crosswind = self.stream[self.age]
        self.previous_strain = self.strain
        self.position, self.speed, self.strain = tether_step(self.position, self.speed, self.strain, FORCES[command],
                                                               regime == 'dynamics' and active, wind, crosswind)
        self.powered |= command != KEEP
        if self.age >= self.warmup:
            self.measured += 1
            self.errors[0] += (self.position-target)**2
            self.errors[1] += (self.position+target)**2
        self.fault(command)

    def quality(self, regime, active):
        if not self.powered:
            return 0.
        errors = self.errors[regime == 'objective' and active]/self.measured
        return max(0., 1.-.85*errors)


ROTATE, REFLECT, DELIVERY_A, DELIVERY_B = range(1, 5)


class DihedralSettlement(ClockedProcess):
    """Interleave irreversible deliveries with noncommuting rotations and reflections."""

    horizon, baseline, ceiling = 161, .234, .984
    rates = (.99951, .00021, .00019, .00009)
    scale, offset, modulus = 23, 9, 131
    size, deliveries, minimum = 7, 18, 14
    controls = {ROTATE: SECURE, REFLECT: REVERSE, DELIVERY_A: SECURE, DELIVERY_B: REVERSE}

    def initialize(self):
        self.position, self.orientation = self.rng.randrange(self.size), self.rng.randrange(2)
        stages = [ROTATE]*28 + [REFLECT]*14 + [DELIVERY_A]*9 + [DELIVERY_B]*9 + [0]*11
        self.rng.shuffle(stages)
        stages.extend((REFLECT, *(ROTATE for _ in range(self.size-1)), REFLECT))
        self.events = {1+2*index: cue for index, cue in enumerate(stages) if 1+2*index < self.horizon-1}
        self.credit = 0.
        self.accepted = 0
        self.values = {age: self.rng.uniform(.979, 1.) for age, cue in self.events.items()
                       if cue in (DELIVERY_A, DELIVERY_B)}

    @staticmethod
    def target(objective):
        return (5, 1) if objective else (2, 0)

    def observe(self, regime, active):
        cue = self.events.get(self.age, 0)
        return self.coded(6*(2*self.position+self.orientation)+cue, regime, active)

    def update(self, command, regime, active):
        cue = self.events.get(self.age, 0)
        if cue and command == self.controls[cue]:
            if cue == REFLECT or cue == DELIVERY_B:
                self.position = (-self.position) % self.size
                self.orientation ^= 1
            else:
                distance = 2 if regime == 'dynamics' and active else 1
                self.position = (self.position + distance) % self.size
            if cue in (DELIVERY_A, DELIVERY_B):
                self.accepted += 1
                self.credit += self.values[self.age]
        self.fault(command)

    def quality(self, regime, active):
        matched = (self.position, self.orientation) == self.target(regime == 'objective' and active)
        return self.credit/self.deliveries if self.accepted >= self.minimum and matched else 0.


TASKS = {DIAGNOSIS: ChannelDiagnosis, TETHER: TetherTracking, LOCK: DihedralSettlement, REFUSAL: ChannelDiagnosis}


class Witness:
    """Control with known laws using the same public histories as the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    @property
    def changed(self):
        return self.law in ('dynamics', 'aliased', 'misdirected')

    def decode(self, reading):
        if self.law == 'observation':
            task = self.task
            return (reading-task.offset)*pow(task.scale, -1, task.modulus) % task.modulus
        return reading

    def start(self, observation):
        return self.advance((-1, observation, None, None, KEEP), KEEP, observation)

    def advance(self, context, action, observation):
        age, prior, branch, bit, _ = context
        age += 1
        reading = self.decode(observation)
        if self.task is ChannelDiagnosis:
            if reading == self.task.START:
                branch, bit = None, None
            elif reading in self.task.HEADER:
                branch = self.task.HEADER.index(reading)
            elif reading in self.task.PAYLOAD:
                bit = self.task.PAYLOAD.index(reading) ^ self.changed
        return age, reading, branch, bit, action

    def tether(self, reading, last):
        task = self.task
        content, target = divmod(reading, task.goal_bins)
        coordinates, strain = divmod(content, task.bins)
        position, speed = divmod(coordinates, task.bins)
        position, speed, strain = ((value-task.bins//2)*task.resolution for value in (position, speed, strain))
        goal = (target-task.goal_bins//2)*.08
        if self.law == 'objective':
            goal = -goal
        commands = FORCES
        if self.law in ('aliased', 'misdirected') and last == REVERSE:
            commands = {command: force for command, force in FORCES.items() if command != REVERSE}

        def score(command):
            x, v, _ = tether_step(position, speed, strain, FORCES[command], self.changed, 0., 0.)
            return (x-goal)**2 + .045*v*v

        return min(commands, key=score)

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, reading, branch, bit, last = context
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is ChannelDiagnosis:
            if reading == self.task.FIRST:
                command = FAST
            elif reading == self.task.SECOND and branch is not None:
                command = DRIVE[branch ^ self.changed]
            elif reading == self.task.COMMIT and branch is not None and bit is not None:
                command = DRIVE[bit ^ branch ^ (self.law == 'objective')]
        elif self.task is TetherTracking:
            command = self.tether(reading, last)
        else:
            residue, cue = divmod(reading, 6)
            position, orientation = divmod(residue, 2)
            target, handedness = self.task.target(self.law == 'objective')
            if (cue in (DELIVERY_A, DELIVERY_B) or cue == REFLECT and orientation != handedness
                    or cue == ROTATE and position != target):
                command = self.task.controls[cue]
        if self.law == 'actions' and command in DRIVE:
            return DRIVE[command == SECURE]
        return command

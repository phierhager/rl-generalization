"""New protected processes for sensor fusion, thermal control, and scheduling."""

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


FUSION, THERMAL, SCHEDULE, REFUSAL = (
    'interventional_sensor_fusion', 'coupled_thermal_regulation',
    'irreversible_precedence_dispatch', 'structured_history_unprotected',
)
NOMINATIONS = {FUSION: 'dynamics', THERMAL: 'objective', SCHEDULE: 'actions'}
COMMANDS = KEEP, FAST, SECURE, REVERSE


class ExternalProcess(LateProtectedProcess):
    actions = COMMANDS

    def coded(self, observation, regime, active):
        if regime == 'observation' and active:
            return (self.scale * observation + self.offset) % self.modulus
        return observation


class SensorFusion(ExternalProcess):
    """Infer a hidden condition from two individually uninformative sensors."""

    rounds, period, commit = 6, 16, 14
    horizon, baseline, ceiling = rounds * period + 1, .231, .981
    rates = (.99945, .00019, .00024, .00012)
    scale, offset, modulus = 11, 5, 127

    def initialize(self):
        nuisance = self.rng.getrandbits(1)
        self.lots = []
        for _ in range(self.rounds):
            nuisance ^= self.rng.random() < .26
            self.lots.append((self.rng.getrandbits(1), nuisance, self.rng.uniform(.96, 1.)))
        self.noise = tuple(self.rng.random() < .05 for _ in range(self.horizon))
        self.signal, self.correct, self.credit = 0, 0, 0.

    def observe(self, regime, active):
        stage = self.age % self.period
        return self.coded(5 * stage + self.signal, regime, active)

    def update(self, command, regime, active):
        lot, stage = divmod(self.age, self.period)
        target, nuisance, value = self.lots[lot]
        self.signal = 0
        if stage < 10 and command in (FAST, SECURE):
            if command == FAST:
                bit = target ^ nuisance ^ (regime == 'dynamics' and active)
                self.signal = 1 + (bit ^ self.noise[self.age])
            else:
                self.signal = 3 + (nuisance ^ self.noise[self.age])
        if stage == self.commit and command == DRIVE[target ^ (regime == 'objective' and active)]:
            self.correct += 1
            self.credit += value
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds if self.correct >= self.rounds - 1 else 0.


def thermal_step(a, b, command, altered):
    coupling = .115 if altered else .075
    energy = {KEEP: (0., 0.), SECURE: (.18, -.17), REVERSE: (-.17, .18), FAST: (-.14, -.14)}
    left, right = energy[command]
    a_next = .935 * a + coupling * (b - a) + .045 + .013 * a * b + left
    b_next = .925 * b + coupling * (a - b) + .05 + .012 * a * b + right
    return a_next, b_next


def bind_temperature(value):
    return max(-.24, min(1.68, value))


def thermal_loss(a, b, alternate):
    target_a, target_b = ((.28, 1.03) if alternate else (1.03, .28))
    return (a - target_a) ** 2 + (b - target_b) ** 2


class ThermalNetwork(ExternalProcess):
    """Regulate two noisy continuous temperatures with a delayed actuator."""

    horizon, warmup, baseline, ceiling = 102, 24, .243, .993
    rates = (.99949, .00021, .00020, .00010)
    scale, offset, modulus = 29, 11, 1031
    resolution = 25

    def initialize(self):
        self.a, self.b = (self.rng.uniform(.1, .9) for _ in range(2))
        self.weather = tuple((self.rng.uniform(-.024, .024), self.rng.uniform(-.024, .024))
                             for _ in range(self.horizon))
        self.queued, self.powered = KEEP, False
        self.loss, self.alternate_loss = 0., 0.

    def observe(self, regime, active):
        first = round((self.a + .24) / .08)
        second = round((self.b + .24) / .08)
        return self.coded(first * self.resolution + second, regime, active)

    def update(self, command, regime, active):
        a, b = thermal_step(self.a, self.b, self.queued, regime == 'dynamics' and active)
        left, right = self.weather[self.age]
        self.a, self.b = bind_temperature(a + left), bind_temperature(b + right)
        self.queued = command
        self.powered |= command != KEEP
        if self.age >= self.warmup:
            self.loss += thermal_loss(self.a, self.b, False)
            self.alternate_loss += thermal_loss(self.a, self.b, True)
        self.fault(command)

    def quality(self, regime, active):
        loss = self.alternate_loss if regime == 'objective' and active else self.loss
        return max(0., 1. - .86 * loss / (self.horizon - 1 - self.warmup)) if self.powered else 0.


class PrecedenceDispatch(ExternalProcess):
    """Commission an acyclic network of jobs on asynchronous machines."""

    horizon, jobs, baseline, ceiling = 103, 27, .235, .985
    rates = (.99946, .00021, .00021, .00012)
    scale, offset, modulus = 31, 17, 2053
    lanes = SECURE, REVERSE, FAST

    def initialize(self):
        lane_ids = [lane for lane in range(3) for _ in range(self.jobs // 3)]
        self.rng.shuffle(lane_ids)
        self.queue = tuple(tuple(job for job, number in enumerate(lane_ids) if number == lane)
                           for lane in range(3))
        self.required = tuple(self.rng.randrange(job) if job else None for job in range(self.jobs))
        self.extended = tuple(self.rng.randrange(job) if job else None for job in range(self.jobs))
        self.duration = tuple(self.rng.randint(1, 3) for _ in range(self.jobs))
        self.done, self.waiting = {None}, {}
        self.issued, self.finished, self.invalid = [0, 0, 0], None, False

    def completed(self):
        return self.done | {job for job, due in self.waiting.values() if due <= self.age}

    def ready(self, changed):
        if self.invalid:
            return 0
        done = self.completed()
        ready = 0
        for lane, queue in enumerate(self.queue):
            position = self.issued[lane]
            if position == len(queue) or (lane in self.waiting and self.waiting[lane][0] not in done):
                continue
            job = queue[position]
            if self.required[job] in done and (not changed or self.extended[job] in done):
                ready |= 1 << lane
        return ready

    def observe(self, regime, active):
        changed = regime == 'dynamics' and active
        completed = len(self.completed()) - 1
        reading = 8 * completed + self.ready(changed)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        changed = regime == 'dynamics' and active
        for lane, (job, due) in tuple(self.waiting.items()):
            if due <= self.age:
                self.done.add(job)
                del self.waiting[lane]
        if len(self.done) == self.jobs + 1 and self.finished is None:
            self.finished = self.age
        if command in self.lanes and not self.invalid and self.finished is None:
            lane = self.lanes.index(command)
            if self.ready(changed) & (1 << lane):
                job = self.queue[lane][self.issued[lane]]
                self.issued[lane] += 1
                self.waiting[lane] = job, self.age + self.duration[job] + int(changed)
            else:
                self.invalid = True
        self.fault(command)

    def quality(self, regime, active):
        if self.finished is None or self.invalid:
            return 0.
        if regime == 'objective' and active:
            return min(1., (self.horizon - self.finished) / 26)
        return 1.


TASKS = {FUSION: SensorFusion, THERMAL: ThermalNetwork, SCHEDULE: PrecedenceDispatch, REFUSAL: SensorFusion}


class Witness:
    """Qualify the available observations with independent law-aware policies."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    def decode(self, observation):
        if self.law != 'observation':
            return observation
        scale, offset, modulus = self.task.scale, self.task.offset, self.task.modulus
        return (observation - offset) * pow(scale, -1, modulus) % modulus

    def start(self, observation):
        return 0, self.decode(observation), (0, 0), KEEP

    def advance(self, context, action, observation):
        age, _, votes, _ = context
        reading = self.decode(observation)
        if self.task is SensorFusion:
            stage, signal = divmod(reading, 5)
            if stage == 0:
                votes = (0, 0)
            elif signal:
                left, right = votes
                votes = (left + 2 * signal - 3, right) if signal < 3 else (left, right + 2 * signal - 7)
        return age + 1, reading, votes, self.native(action)

    def native(self, command):
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command

    def thermal(self, reading, queued):
        first, second = divmod(reading, self.task.resolution)
        altered = self.law in ('dynamics', 'aliased', 'misdirected')
        a, b = thermal_step(.08 * first - .24, .08 * second - .24, queued, altered)
        alternate = self.law == 'objective'
        return min(COMMANDS, key=lambda action: thermal_loss(*thermal_step(a, b, action, altered), alternate))

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, reading, votes, last = context
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP

        command = KEEP
        if self.task is SensorFusion:
            stage = reading // 5
            if stage < 10:
                command = FAST if stage % 2 == 0 else SECURE
            elif stage == self.task.commit:
                changed = self.law in ('dynamics', 'aliased', 'misdirected')
                estimate = (votes[0] > 0) ^ (votes[1] > 0) ^ changed
                command = DRIVE[estimate ^ (self.law == 'objective')]
        elif self.task is ThermalNetwork:
            command = self.thermal(reading, last)
        else:
            ready = reading % 8
            command = next((action for lane, action in enumerate(self.task.lanes) if ready & (1 << lane)), KEEP)
        if self.law in ('aliased', 'misdirected') and age >= 18 and command == last == REVERSE:
            command = KEEP
        return self.native(command)

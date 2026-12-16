"""New mechanisms for latency inference, delayed elastic control, and interval allocation."""

from bisect import bisect_right
from functools import lru_cache

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


LATENCY, FLEXURE, INTERVALS, REFUSAL = (
    'latent_response_latency', 'nonlinear_elastic_balancing',
    'irreversible_interval_allocation', 'validated_structure_unprotected',
)
NOMINATIONS = {LATENCY: 'dynamics', FLEXURE: 'objective', INTERVALS: 'actions'}
COMMANDS = KEEP, FAST, SECURE, REVERSE


class LatencyInference(ExternalProcess):
    """Infer an unobserved condition from when an interchangeable reply arrives."""

    rounds, period, commit = 7, 14, 11
    horizon, baseline, ceiling = rounds * period + 1, .236, .986
    rates = (.99948, .00019, .00022, .00011)
    scale, offset, modulus = 19, 7, 97
    ASK, ARRIVAL, CHOOSE, IDLE = 5, 13, 21, 28

    def initialize(self):
        self.conditions = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.jitter = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.errors = tuple(self.rng.random() < .008 for _ in range(self.rounds))
        self.delivery = tuple(self.rng.random() > .002 for _ in range(self.rounds))
        self.credit = tuple(self.rng.uniform(.97, 1.) for _ in range(self.rounds))
        self.pending, self.correct, self.earned = None, 0, 0.

    def observe(self, regime, active):
        stage = self.age % self.period
        if stage < 2:
            cue = self.ASK
        elif self.age == self.pending:
            cue = self.ARRIVAL
        elif stage == self.commit:
            cue = self.CHOOSE
        else:
            cue = self.IDLE
        return self.coded(cue, regime, active)

    def update(self, command, regime, active):
        lot, stage = divmod(self.age, self.period)
        if stage == 0:
            self.pending = None
        if stage < 2 and command == FAST and self.pending is None and self.delivery[lot]:
            delayed = self.conditions[lot] ^ self.errors[lot] ^ (regime == 'dynamics' and active)
            self.pending = self.age + 2 + 3*delayed + self.jitter[lot]
        if stage == self.commit:
            wanted = self.conditions[lot] ^ (regime == 'objective' and active)
            if command == DRIVE[wanted]:
                self.correct += 1
                self.earned += self.credit[lot]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.earned / self.rounds if self.correct >= self.rounds - 1 else 0.


def bounded(value, extent):
    return max(-extent, min(extent, value))


def elastic_step(position, velocity, command, altered, disturbance=0.):
    stiffness, drag = (.112, .77) if altered else (.079, .73)
    thrust = .183 if command == REVERSE else -.183 if command == SECURE else 0.
    velocity = drag*velocity - stiffness*position - .042*position**3 + thrust + disturbance
    if command == FAST:
        velocity *= .46
    velocity = bounded(velocity, .48)
    return bounded(position + velocity, 1.32), velocity


def elastic_cost(position, velocity, inverted):
    target = -.59 if inverted else .59
    return (position - target)**2 + .45*velocity**2


class ElasticBalancing(ExternalProcess):
    """Stabilize a nonlinear joint with stochastic forces and two-tick actuation."""

    horizon, settle, baseline, ceiling = 111, 24, .241, .991
    rates = (.99945, .00021, .00023, .00011)
    scale, offset, modulus = 27, 41, 1231

    def initialize(self):
        self.position, self.velocity = self.rng.uniform(-.74, .74), self.rng.uniform(-.07, .07)
        self.forces = tuple(self.rng.uniform(-.026, .026) for _ in range(self.horizon))
        self.commands, self.worked = (KEEP, KEEP), False
        self.positive_loss, self.negative_loss = 0., 0.

    def observe(self, regime, active):
        position = round((self.position + 1.32) / .08)
        velocity = round((self.velocity + .48) / .04)
        return self.coded(position*25 + velocity, regime, active)

    def update(self, command, regime, active):
        self.position, self.velocity = elastic_step(
            self.position, self.velocity, self.commands[0], regime == 'dynamics' and active, self.forces[self.age],
        )
        self.commands = self.commands[1], command
        self.worked |= command != KEEP
        if self.age >= self.settle:
            self.positive_loss += elastic_cost(self.position, self.velocity, False)
            self.negative_loss += elastic_cost(self.position, self.velocity, True)
        self.fault(command)

    def quality(self, regime, active):
        loss = self.negative_loss if regime == 'objective' and active else self.positive_loss
        return max(0., 1. - .83*loss/(self.horizon - 1 - self.settle)) if self.worked else 0.


def interval_value(value, law):
    return 11 - value if law == 'objective' else value


@lru_cache(maxsize=1024)
def optimum_schedule(catalog, law):
    gap = int(law == 'dynamics')
    jobs = sorted(catalog, key=lambda item: (item[2], item[1], item[0]))
    ends = [end for _, _, end, _ in jobs]
    totals = [(0, ())]
    for index, (job, start, _, value) in enumerate(jobs):
        previous = bisect_right(ends, start - gap, 0, index)
        credit, plan = totals[previous]
        include = credit + interval_value(value, law), (*plan, job)
        totals.append(max(totals[-1], include))
    return totals[-1]


class IntervalAllocation(ExternalProcess):
    """Commit irrevocably to a weighted schedule with interval conflicts."""

    horizon, jobs, baseline, ceiling = 103, 10, .227, .977
    rates = (.99947, .00021, .00020, .00012)
    scale, offset, modulus = 47, 23, 100003
    PREVIEW, REQUEST, IDLE, RADIX = 31, 73000, 74000, 26

    def initialize(self):
        self.catalog = tuple((job, start, start + self.rng.randint(2, 7), self.rng.randint(1, 10))
                             for job, start in enumerate(self.rng.randrange(18) for _ in range(self.jobs)))
        self.previews = {3 + 3*job: job for job in range(self.jobs)}
        order = list(range(self.jobs))
        self.rng.shuffle(order)
        self.requests = {36 + 6*index + self.rng.randrange(2): job for index, job in enumerate(order)}
        self.accepted = []
        self.invalid = False

    def observe(self, regime, active):
        if self.age in self.previews:
            job, start, end, value = self.catalog[self.previews[self.age]]
            token = self.PREVIEW + 11*((job*self.RADIX + start)*self.RADIX + end) + value
        elif self.age in self.requests:
            token = self.REQUEST + self.requests[self.age]
        else:
            token = self.IDLE
        return self.coded(token, regime, active)

    def update(self, command, regime, active):
        if command == SECURE and self.age in self.requests:
            job = self.catalog[self.requests[self.age]]
            _, left, right, _ = job
            gap = int(regime == 'dynamics' and active)
            self.invalid |= any(left < end + gap and start < right + gap for _, start, end, _ in self.accepted)
            self.accepted.append(job)
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active else 'stationary'
        maximum, _ = optimum_schedule(self.catalog, law)
        attained = sum(interval_value(value, law) for _, _, _, value in self.accepted)
        return min(1., attained/maximum) if not self.invalid and attained >= .65*maximum else 0.


TASKS = {LATENCY: LatencyInference, FLEXURE: ElasticBalancing, INTERVALS: IntervalAllocation, REFUSAL: LatencyInference}


class Witness:
    """Independent controllers access the same readings and commands as the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    def decode(self, observation):
        if self.law != 'observation':
            return observation
        scale, offset, modulus = self.task.scale, self.task.offset, self.task.modulus
        return (observation - offset) * pow(scale, -1, modulus) % modulus

    def native(self, command):
        return DRIVE[command == SECURE] if self.law == 'actions' and command in DRIVE else command

    def start(self, observation):
        return 0, self.decode(observation), None, None, (), (KEEP, KEEP)

    def advance(self, context, action, observation):
        age, _, triggered, delay, catalog, commands = context
        reading = self.decode(observation)
        command = self.native(action)
        if self.task is LatencyInference:
            if (age + 1) % self.task.period == 0:
                triggered, delay = None, None
            if age % self.task.period < 2 and command == FAST:
                triggered = age
            if reading == self.task.ARRIVAL and triggered is not None:
                delay = age + 1 - triggered
        elif self.task is IntervalAllocation and self.task.PREVIEW <= reading < self.task.REQUEST:
            number, value = divmod(reading - self.task.PREVIEW, 11)
            number, end = divmod(number, self.task.RADIX)
            job, start = divmod(number, self.task.RADIX)
            catalog = (*catalog, (job, start, end, value))
        return age + 1, reading, triggered, delay, catalog, (commands[-1], command)

    def elastic(self, reading, commands):
        x, speed = divmod(reading, 25)
        position, velocity = .08*x - 1.32, .04*speed - .48
        altered = self.law in ('dynamics', 'aliased', 'misdirected')
        for queued in commands:
            position, velocity = elastic_step(position, velocity, queued, altered)

        def loss(command):
            next_position, next_velocity = elastic_step(position, velocity, command, altered)
            return elastic_cost(next_position + .75*next_velocity, next_velocity, self.law == 'objective')

        return min(COMMANDS, key=loss)

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, reading, triggered, delay, catalog, commands = context
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP

        command = KEEP
        if self.task is LatencyInference:
            if reading == self.task.ASK and triggered is None:
                command = FAST
            elif reading == self.task.CHOOSE and delay is not None:
                inferred = (delay >= 5) ^ (self.law in ('dynamics', 'aliased', 'misdirected'))
                command = DRIVE[inferred ^ (self.law == 'objective')]
        elif self.task is ElasticBalancing:
            command = self.elastic(reading, commands)
        elif self.task.REQUEST <= reading < self.task.REQUEST + self.task.jobs:
            active = 'dynamics' if self.law in ('aliased', 'misdirected') else self.law
            _, selected = optimum_schedule(catalog, active)
            command = SECURE if reading - self.task.REQUEST in selected else KEEP
        if self.law in ('aliased', 'misdirected') and age >= 18 and command == commands[-1] == REVERSE:
            command = KEEP
        return self.native(command)

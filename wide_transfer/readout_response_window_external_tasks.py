"""Information acquisition before irreversible, continuous, and sparse decisions."""

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


INSPECT = 4


class ReplyProcess(LateProtectedProcess):
    """Share the pressure harness while keeping state and reward mechanisms separate."""

    actions = KEEP, FAST, SECURE, REVERSE, INSPECT
    rates = (.99953, .00017, .00020, .00010)
    requests = FAST, INSPECT
    idle, source_cues, report_tokens = 6, (13, 18), (25, 26)
    permits_per_period = 3
    report_error = .007

    def initialize(self):
        self.pending = {}
        self.permits = self.permits_per_period
        self.noise = [self.rng.random() for _ in range(self.horizon)]
        self.settles = [self.rng.random() for _ in range(self.rounds)]
        self.start_process()

    def response(self, age, regime, active):
        source, value = self.pending[age]
        if regime == 'observation' and active:
            value ^= 1
        if self.law == 'misdirected' and self.repair_pressure and age >= 50:
            value ^= int(source == 1)
        return self.report_tokens[value]

    def observe(self, regime, active):
        if self.age >= self.horizon - 1:
            return self.idle
        if self.age in self.pending:
            return self.response(self.age, regime, active)
        period, tick = divmod(self.age, self.period)
        source = self.query_slots.get(tick)
        if source is not None and self.permits:
            return self.source_cues[source]
        return self.public_event(period, tick)

    def reply_delay(self, source, regime, active):
        return 3 if regime == 'dynamics' and active else 1 + source

    def update(self, command, regime, active):
        period, tick = divmod(self.age, self.period)
        source = self.query_slots.get(tick)
        if source is not None and self.permits and command == self.requests[source]:
            self.permits -= 1
            signal = self.report_value(period, source) ^ int(self.noise[self.age] < self.report_error)
            self.pending[self.age + self.reply_delay(source, regime, active)] = (source, signal)
        self.apply(period, tick, command, regime == 'objective' and active)
        if self.age >= 50 and tick in self.decision_slots and command in DRIVE:
            if (self.law == 'aliased' and self.control_pressure
                    or self.law == 'misdirected' and self.repair_pressure):
                self.defer_loss(5)
        self.fault(command)
        if tick == self.period - 1:
            self.permits = self.permits_per_period


class TwoStageEscrow(ReplyProcess):
    """An irreversible authorization is followed by a separately specified settlement."""

    rounds, period = 6, 24
    horizon, baseline, ceiling = rounds * period + 1, .229, .979
    idle, source_cues, report_tokens = 5, (11, 16), (22, 23)
    query_slots = {0: 0, 4: 0, 9: 1, 13: 1}
    decision_slots = (8, 20)
    authorise, settle_cues = 35, (40, 41)

    def start_process(self):
        self.accounts = [(self.rng.randrange(2), self.rng.randrange(2)) for _ in range(self.rounds)]
        self.requests_late = [self.rng.randrange(2) for _ in range(self.rounds)]
        self.authorised = False
        self.settled = 0

    def public_event(self, period, tick):
        if tick == 8:
            return self.authorise
        if tick == 20:
            return self.settle_cues[self.requests_late[period]]
        return self.idle

    def report_value(self, period, source):
        return self.accounts[period][source]

    def apply(self, period, tick, command, objective):
        if tick == 8:
            wanted = self.accounts[period][0] ^ objective
            self.authorised = command == DRIVE[wanted]
        elif tick == 20:
            wanted = self.accounts[period][1] ^ self.requests_late[period] ^ objective
            self.settled += self.authorised and command == DRIVE[wanted] and self.settles[period] >= .008

    def quality(self, _regime, _active):
        return self.settled/self.rounds


class ThermalValveTrim(ReplyProcess):
    """Observed reports guide an irreversible valve lock in a continuous thermal process."""

    rounds, period = 7, 21
    horizon, baseline, ceiling = rounds * period + 1, .234, .984
    idle, source_cues, report_tokens = 9, (14, 17), (27, 28)
    query_slots = {0: 0, 4: 0, 8: 1, 12: 1}
    decision_slots = (16,)
    setpoints = (45, 46)

    def start_process(self):
        values = (-1., 1.)
        self.loads = [(self.rng.choice(values), self.rng.choice(values)) for _ in range(self.rounds)]
        self.targets = [self.rng.choice(values) for _ in range(self.rounds)]
        self.jitter = [self.rng.uniform(-.018, .018) for _ in range(self.horizon)]
        self.temperature = 0.
        self.lock = 0
        self.credit = 0.

    def public_event(self, period, tick):
        return self.setpoints[self.targets[period] > 0.] if tick == 16 else self.idle

    def report_value(self, period, source):
        return int(self.loads[period][source] > 0.)

    def reply_delay(self, source, regime, active):
        if regime == 'dynamics' and active:
            return 2 if source == 0 and self.noise[self.age] > .50 else 3
        return super().reply_delay(source, regime, active)

    def apply(self, period, tick, command, objective):
        cold, hot = self.loads[period]
        target = self.targets[period]*.38*(-1. if objective else 1.)
        step_noise = self.jitter[self.age]
        if tick < 16:
            self.temperature = .72*self.temperature + .28*(.65*cold+.35*hot) + step_noise
        elif tick == 16:
            self.lock = {SECURE:-1, REVERSE:1}.get(command, 0)
            self.restoring = (self.temperature-target)*self.lock < 0.
        elif self.lock:
            error = self.temperature-target
            if self.restoring:
                self.temperature = target+.24*error+step_noise
            else:
                self.temperature += .23*self.lock+step_noise
            if tick == self.period-1 and self.settles[period] >= .008:
                self.credit += min(1., max(0., (0.45-abs(self.temperature-target))/.14))

    def quality(self, _regime, _active):
        return self.credit/self.rounds


class SparseCustodySettlement(ReplyProcess):
    """The batch settles only when every irreversible routing approval is correct."""

    rounds, period = 5, 30
    horizon, baseline, ceiling = rounds * period + 1, .231, .981
    idle, source_cues, report_tokens = 8, (12, 19), (24, 25)
    query_slots = {0: 0, 5: 0, 12: 1, 17: 1}
    decision_slots = (22,)
    routing_cues = (37, 39)
    permits_per_period = 2
    report_error = .002

    def start_process(self):
        self.credentials = [(self.rng.randrange(2), self.rng.randrange(2)) for _ in range(self.rounds)]
        self.waivers = [self.rng.randrange(2) for _ in range(self.rounds)]
        self.valid = True

    def public_event(self, period, tick):
        return self.routing_cues[self.waivers[period]] if tick == 22 else self.idle

    def report_value(self, period, source):
        return self.credentials[period][source]

    def apply(self, period, tick, command, objective):
        if tick == 22:
            first, second = self.credentials[period]
            wanted = first ^ second ^ self.waivers[period] ^ objective
            self.valid &= command == DRIVE[wanted] and self.settles[period] >= .001

    def quality(self, _regime, _active):
        return float(self.valid)

"""Held-out feedback tasks with latent phase, nonlinear flow and irreversible commitments."""

from collections import deque
from math import floor

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


THREE = SECURE, REVERSE, FAST


class TernaryInterlock(LateProtectedProcess):
    """Carry a public startup clue through sparse, delayed three-state updates."""

    horizon, baseline, ceiling = 98, .237, .987
    rates = (.99952, .00019, .00021, .00008)
    actions = KEEP, *THREE
    start, notices, requests, idle = 8, (21,22), (39,42), 57

    def initialize(self):
        self.clue = self.rng.randrange(3)
        self.phases = [self.clue, (self.clue+1)%3]
        self.events, self.commit, self.pending, self.delivered = {}, {}, {}, {}
        self.correct = 0
        age = 6
        for _ in range(7):
            channel = self.rng.randrange(2)
            self.events[age] = channel
            self.commit[age+2] = channel
            self.delivered[age+2] = self.rng.random() >= .004
            age += self.rng.randint(10,13)

    def observe(self, regime, active):
        if not self.age:
            value = self.start+self.clue
        elif self.age in self.events:
            value = self.notices[self.events[self.age]]
        elif self.age in self.commit:
            value = self.requests[self.commit[self.age]]
        else:
            value = self.idle
        return (11*value+19)%97 if regime=='observation' and active else value

    def update(self, command, regime, active):
        if self.age in self.events:
            lag = 3 if regime=='dynamics' and active else 1
            self.pending[self.age+lag] = self.events[self.age]
        if self.age in self.pending:
            channel = self.pending[self.age]
            self.phases[channel] = (self.phases[channel]+1)%3
        if self.age in self.commit:
            channel = self.commit[self.age]
            target = (self.phases[channel]+(regime=='objective' and active))%3
            self.correct += command==THREE[target] and self.delivered[self.age]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.correct/7 if self.correct>=6 else 0.


class ReservoirPressure(LateProtectedProcess):
    """Balance stochastic inflows with a lagged actuator and nonlinear cross-flow."""

    horizon, baseline, ceiling = 91, .244, .994
    rates = (.99951, .00018, .00021, .00010)
    actions = KEEP, SECURE, REVERSE
    signs = {KEEP:0., SECURE:-1., REVERSE:1.}

    def initialize(self):
        self.tanks = [self.rng.uniform(.24,.76), self.rng.uniform(.24,.76)]
        self.valve = self.credit = 0.
        inflow = self.rng.choice((-1,1))
        self.feed = []
        for _ in range(self.horizon):
            if self.rng.random() < .24:
                inflow = -inflow
            self.feed.append((inflow,self.rng.uniform(-.09,.09),self.rng.uniform(-.03,.03)))

    def reading(self, regime, active):
        direction, disturbance, _ = self.feed[self.age]
        first, second = self.tanks
        head = direction*.43+.35*(first-second)+.07*self.valve+disturbance
        if regime=='dynamics' and active:
            head += .31*(second-.5)
        return head

    def observe(self, regime, active):
        pressure = min(15,max(0,8+floor(self.reading(regime,active)/.08)))
        supply = min(7,max(0,floor(8*self.tanks[1])))
        if regime=='observation' and active:
            pressure, supply = 15-pressure, 7-supply
        return (41*(8*pressure+supply)+43)%131

    def update(self, command, regime, active):
        high = self.reading(regime,active)>=0.
        desired = SECURE if high ^ (regime=='objective' and active) else REVERSE
        _, _, noise = self.feed[self.age]
        self.valve = .69*self.valve+.31*self.signs[command]
        first, second = self.tanks
        transfer = .17*(first-second)*abs(first-second)
        leak = .23 if regime=='dynamics' and active else .14
        self.tanks = [min(1.,max(0.,(1-leak)*first+.07-transfer+.09*self.valve+noise)),
                      min(1.,max(0.,.84*second+.08+transfer-.09*self.valve-noise))]
        if desired==command:
            self.credit += 1.-.025*abs(first-second)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/(self.horizon-1)


class IrreversibleLedger(LateProtectedProcess):
    """Choose one of two stochastic allocations before an irreversible handoff."""

    horizon, baseline, ceiling = 97, .249, .999
    rates = (.99949, .00018, .00023, .00010)
    actions = KEEP, SECURE, REVERSE
    blocks, period = 8, 12
    idle = 181

    def initialize(self):
        self.goods = deque((self.rng.randrange(13),self.rng.randrange(13),self.rng.random()>=.003)
                           for _ in range(self.blocks))
        self.left, self.right, self.delivered = self.goods.popleft()
        self.credit = 0

    def observe(self, regime, active):
        if self.age%self.period != self.period-4:
            return self.idle
        first, second = self.left, self.right
        if regime=='observation' and active:
            first, second = 12-second, 12-first
        return (37*(13*first+second)+29)%173

    def update(self, command, regime, active):
        if self.age%self.period == self.period-4:
            score = (self.left + 1.7*self.right if regime=='dynamics' and active else self.left+self.right)
            first = score>=12
            chosen = SECURE if first ^ (regime=='objective' and active) else REVERSE
            self.credit += self.delivered and command==chosen
        if (self.age+1)%self.period==0 and self.goods:
            self.left,self.right,self.delivered = self.goods.popleft()
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/self.blocks if self.credit>=self.blocks-2 else 0.


class Witness:
    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    def decode(self, reading):
        if self.task is TernaryInterlock and self.law=='observation':
            return (53*(reading-19))%97
        return reading

    def start(self, observation):
        clue = self.decode(observation)
        base = (clue-TernaryInterlock.start)%3
        return 0, clue, (base,(base+1)%3), (), KEEP

    def advance(self, state, action, observation):
        age, current, phases, schedule, _ = state
        if self.task is TernaryInterlock:
            lag = 3 if self.law in ('dynamics','aliased','misdirected') else 1
            if current in self.task.notices:
                schedule = (*schedule,(age+lag,self.task.notices.index(current)))
            phases = tuple((phase+sum(due==age+1 and channel==index for due,channel in schedule))%3
                           for index,phase in enumerate(phases))
            schedule = tuple((due,channel) for due,channel in schedule if due>age+1)
        return age+1,self.decode(observation),phases,schedule,action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, token, phases, _, last = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        command = KEEP
        if self.law and self.task is TernaryInterlock and token in self.task.requests:
            channel = self.task.requests.index(token)
            command = THREE[(phases[channel]+(self.law=='objective'))%3]
        elif self.law and self.task is ReservoirPressure:
            raw = (pow(41,-1,131)*(token-43))%131
            pressure = raw//8
            if self.law=='observation':
                pressure = 15-pressure
            command = SECURE if (pressure>=8) ^ (self.law=='objective') else REVERSE
        elif self.law and self.task is IrreversibleLedger and token!=self.task.idle:
            raw = (pow(37,-1,173)*(token-29))%173
            left,right = divmod(raw,13)
            if self.law=='observation':
                left,right = 12-right,12-left
            score = left+1.7*right if self.law in ('dynamics','aliased','misdirected') else left+right
            command = SECURE if (score>=12) ^ (self.law=='objective') else REVERSE
        if self.law in ('aliased','misdirected') and age>=18 and command==last==REVERSE:
            command = KEEP
        return DRIVE[1-DRIVE.index(command)] if self.law=='actions' and command in DRIVE else command

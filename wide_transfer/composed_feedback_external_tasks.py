"""Held-out nested obligations, inertial motion control, and coupled commitments."""

from functools import lru_cache
from math import floor

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE


STACK, RAIL, BOOKING, REFUSAL = ('nested_obligation_service','stochastic_rail_capture',
                                 'capacity_coupled_booking','composed_feedback_unprotected')
NOMINATIONS = {STACK:'dynamics', RAIL:'objective', BOOKING:'actions'}


def clamp(value, minimum, maximum):
    return min(maximum,max(minimum,value))


class NestedObligations(LateProtectedProcess):
    """Resolve public obligations under a hidden stack or queue discipline."""

    horizon, baseline, ceiling = 91, .233, .983
    rates = (.99948,.00018,.00023,.00011)
    issue, request, idle = (14,25), 40, 56

    def initialize(self):
        self.events, self.delivered = {}, {}
        self.pending, self.score = [],0
        issued = requested = 0
        age = 4
        while requested<8:
            write = issued<4 or issued<8 and (issued==requested or self.rng.random()<.47)
            if write:
                self.events[age] = self.rng.choice(self.issue)
                issued += 1
            else:
                self.events[age] = self.request
                self.delivered[age] = self.rng.random()>=.003
                requested += 1
            age += self.rng.randint(4,5)

    def observe(self, regime, active):
        token = self.events.get(self.age,self.idle)
        return (19*token+23)%89 if regime=='observation' and active else token

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event in self.issue:
            self.pending.append(self.issue.index(event))
        elif event==self.request:
            wanted = self.pending.pop(0 if regime=='dynamics' and active else -1)
            wanted ^= regime=='objective' and active
            self.score += command==DRIVE[wanted] and self.delivered[self.age]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.score/8 if self.score>=7 else 0.


class RailCapture(LateProtectedProcess):
    """Drive an inertial body into a target band and hold it under random gusts."""

    horizon, baseline, ceiling = 93, .242, .992
    rates = (.99949,.00020,.00021,.00010)
    command_drive = {KEEP:0.,SECURE:-1.,REVERSE:1.}
    target, settle = .79, 22

    def initialize(self):
        self.x, self.speed = self.rng.uniform(-.10,.10),self.rng.uniform(-.04,.04)
        self.actuator, self.credit, self.moved = 0.,0,False
        self.direction = self.rng.randrange(2)
        self.gust = tuple(self.rng.uniform(-.021,.021) for _ in range(self.horizon))

    def observe(self, regime, active):
        position = clamp(14+floor(self.x/.09),0,27)
        speed = clamp(8+floor(self.speed/.043),0,15)
        token = (self.direction*28+position)*16+speed
        return (17*token+37)%907 if regime=='observation' and active else token

    def update(self, command, regime, active):
        altered = regime=='dynamics' and active
        self.moved |= command!=KEEP
        self.actuator = .48*self.actuator+.52*self.command_drive[command]
        inertia,gain = (.70,.126) if altered else (.55,.151)
        self.speed = inertia*self.speed+gain*self.actuator-.072*self.x**3+self.gust[self.age]
        self.x = clamp(self.x+self.speed,-1.18,1.18)
        target = self.target if self.direction ^ (regime=='objective' and active) else -self.target
        if self.age>=self.settle and abs(self.x-target)<=.27 and abs(self.speed)<=.19:
            self.credit += 1
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/(self.horizon-1-self.settle) if self.moved else 0.


def prices(cost, value, label, law):
    return cost+(law=='dynamics' and label%2==0), 11-value if law=='objective' else value


@lru_cache(maxsize=512)
def optimize(items, capacity, law):
    choices = [(0,()) for _ in range(capacity+1)]
    for label,cost,value in items:
        weight,reward = prices(cost,value,label,law)
        for budget in range(capacity,weight-1,-1):
            before,picks = choices[budget-weight]
            candidate = before+reward,(*picks,label)
            if candidate>choices[budget]:
                choices[budget] = candidate
    return choices[-1]


class CoupledBooking(LateProtectedProcess):
    """Preview a catalog, then commit to a globally feasible allocation in shuffled order."""

    horizon, baseline, ceiling = 101, .246, .996
    rates = (.99947,.00020,.00022,.00011)
    items, preview_base, request_base, idle = 9,120,730,900

    def initialize(self):
        self.capacity = self.rng.randint(7,10)
        self.catalogue = tuple((label,self.rng.randint(2,4),self.rng.randint(2,9)) for label in range(self.items))
        sequence = list(range(self.items))
        self.rng.shuffle(sequence)
        self.previews = {4+3*label:label for label in range(self.items)}
        self.requests = {34+7*place:label for place,label in enumerate(sequence)}
        self.chosen = []

    def observe(self, regime, active):
        if self.age==0:
            token = 2+self.capacity
        elif self.age in self.previews:
            label,cost,value = self.catalogue[self.previews[self.age]]
            token = self.preview_base+64*label+16*(cost-1)+(value-1)
        elif self.age in self.requests:
            token = self.request_base+self.requests[self.age]
        else:
            token = self.idle
        return (31*token+41)%1009 if regime=='observation' and active else token

    def update(self, command, regime, active):
        if command==SECURE and self.age in self.requests:
            self.chosen.append(self.catalogue[self.requests[self.age]])
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active else 'stationary'
        spent = rewards = 0
        for label,cost,value in self.chosen:
            weight,earned = prices(cost,value,label,law)
            spent += weight
            rewards += earned
        if spent>self.capacity:
            return 0.
        maximum,_ = optimize(self.catalogue,self.capacity,law)
        return rewards/maximum


TASKS = {STACK:NestedObligations, RAIL:RailCapture, BOOKING:CoupledBooking, REFUSAL:NestedObligations}


class Witness:
    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task,law,diagnostic
        self.representation = self

    def decode(self, observation):
        if self.law!='observation':
            return observation
        multiplier, offset, modulus = {NestedObligations:(19,23,89), RailCapture:(17,37,907),
                                      CoupledBooking:(31,41,1009)}[self.task]
        return (observation-offset)*pow(multiplier,-1,modulus)%modulus

    def start(self, observation):
        token = self.decode(observation)
        return 0,token,token-2,(),KEEP

    def advance(self, state, action, observation):
        age,token,capacity,history,_ = state
        if self.task is NestedObligations:
            if token in self.task.issue:
                history = (*history,self.task.issue.index(token))
            elif token==self.task.request:
                history = history[1:] if self.law in ('dynamics','aliased','misdirected') else history[:-1]
        elif self.task is CoupledBooking and self.task.preview_base<=token<self.task.request_base:
            label,detail = divmod(token-self.task.preview_base,64)
            cost,value = divmod(detail,16)
            history = (*history,(label,cost+1,value+1))
        return age+1,self.decode(observation),capacity,history,action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age,token,capacity,history,last = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is NestedObligations and token==self.task.request and history:
            index = 0 if self.law in ('dynamics','aliased','misdirected') else -1
            command = DRIVE[history[index] ^ (self.law=='objective')]
        elif self.task is RailCapture:
            side,reading = divmod(token,28*16)
            position,speed = divmod(reading,16)
            target = self.task.target if side ^ (self.law=='objective') else -self.task.target
            position = (position-13.5)*.09
            speed = (speed-7.5)*.043
            error = target-position-1.36*speed
            command = REVERSE if error>.085 else SECURE if error<-.085 else KEEP
        elif (self.task is CoupledBooking and self.task.request_base<=token<self.task.request_base+self.task.items
              and 7<=capacity<=10 and len(history)==self.task.items):
            law = 'dynamics' if self.law in ('aliased','misdirected') else self.law
            _,chosen = optimize(history,capacity,law)
            command = SECURE if token-self.task.request_base in chosen else REVERSE
        if self.law in ('aliased','misdirected') and age>=18 and command==last==REVERSE:
            command = KEEP
        return DRIVE[1-DRIVE.index(command)] if self.law=='actions' and command in DRIVE else command

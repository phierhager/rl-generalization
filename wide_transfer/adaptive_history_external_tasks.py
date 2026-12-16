"""New edited histories, circular inertial control, and irreversible pair assembly."""

from math import floor, pi, sin, tau

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE


CHECKSUM, BEARING, ASSEMBLY, REFUSAL = ('edited_signal_checksum','stochastic_bearing_capture',
                                         'irreversible_pair_assembly','adaptive_history_unprotected')
NOMINATIONS = {CHECKSUM:'dynamics', BEARING:'objective', ASSEMBLY:'actions'}


def clamp(value, lower, upper):
    return min(upper,max(lower,value))


def signed_angle(value):
    return (value+pi)%tau-pi


class EditedChecksum(LateProtectedProcess):
    """Carry a checksum across batches of changing public edits."""

    horizon, baseline, ceiling = 101, .239, .989
    rates = (.99945,.00020,.00023,.00012)
    data, erase, request, idle = (11,19),27,41,59
    period = 12

    def initialize(self):
        self.events, self.delivered = {}, {}
        self.bits, self.carry, self.correct = [],0,0
        for block in range(8):
            base = block*self.period
            for age in (1,3,5):
                self.events[base+age] = self.rng.choice(self.data)
            if self.rng.random()<.38:
                self.events[base+7] = self.erase
            age = base+self.rng.randint(9,10)
            self.events[age] = self.request
            self.delivered[age] = self.rng.random()>=.003

    def observe(self, regime, active):
        token = self.events.get(self.age,self.idle)
        return (23*token+17)%97 if regime=='observation' and active else token

    def update(self, command, regime, active):
        token = self.events.get(self.age)
        if token in self.data:
            self.bits.append(self.data.index(token) ^ (regime=='dynamics' and active))
        elif token==self.erase and self.bits:
            self.bits.pop()
        elif token==self.request:
            self.carry ^= sum(self.bits)%2
            self.bits.clear()
            desired = self.carry ^ (regime=='objective' and active)
            self.correct += command==DRIVE[desired] and self.delivered[self.age]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.correct/8 if self.correct>=7 else 0.


class BearingCapture(LateProtectedProcess):
    """Stabilize a perturbed heading on a circle using lagged torque."""

    horizon, baseline, ceiling = 96, .248, .998
    rates = (.99949,.00019,.00022,.00010)
    signs = {KEEP:0.,SECURE:-1.,REVERSE:1.}
    heading_buckets, speed_buckets, settle = 48,16,27

    def initialize(self):
        self.bearing = self.rng.uniform(-pi,pi)
        self.speed = self.rng.uniform(-.045,.045)
        self.beacon = self.rng.randrange(4)
        self.inertia, self.stayed, self.acted = 0.,0,False
        self.wind = tuple(self.rng.uniform(-.023,.023) for _ in range(self.horizon))

    def observe(self, regime, active):
        heading = clamp(floor((self.bearing+pi)*self.heading_buckets/tau),0,self.heading_buckets-1)
        velocity = clamp(8+floor(self.speed/.052),0,self.speed_buckets-1)
        signal = (self.beacon*self.heading_buckets+heading)*self.speed_buckets+velocity
        return (37*signal+107)%4099 if regime=='observation' and active else signal

    def update(self, command, regime, active):
        changed = regime=='dynamics' and active
        inertia, torque = (.64,.123) if changed else (.51,.155)
        self.acted |= command!=KEEP
        self.inertia = .49*self.inertia+.51*self.signs[command]
        self.speed = inertia*self.speed+torque*self.inertia+.012*sin(2*self.bearing)+self.wind[self.age]
        self.bearing = signed_angle(self.bearing+self.speed)
        desired = self.beacon*pi/2+(pi if regime=='objective' and active else 0.)
        if self.age>=self.settle and abs(signed_angle(self.bearing-desired))<=.37 and abs(self.speed)<=.19:
            self.stayed += 1
        self.fault(command)

    def quality(self, _regime, _active):
        return self.stayed/(self.horizon-1-self.settle) if self.acted else 0.


def better(first, other, law):
    label,value = first
    rival,value_other = other
    if law=='dynamics':
        value += 3*(label%2)
        value_other += 3*(rival%2)
    wins = (value,label)>(value_other,rival)
    return wins ^ (law=='objective')


class PairAssembly(LateProtectedProcess):
    """Complete complementary paired commitments in a shuffled irreversible order."""

    horizon, baseline, ceiling = 99, .232, .982
    rates = (.99947,.00019,.00023,.00011)
    items, preview, request, idle = 8,110,700,811

    def initialize(self):
        order = list(range(self.items))
        self.rng.shuffle(order)
        self.partner = {}
        for first,second in zip(order[::2],order[1::2],strict=True):
            self.partner[first],self.partner[second] = second,first
        self.values = tuple(self.rng.randrange(8) for _ in range(self.items))
        self.preview_at = {4+3*label:label for label in range(self.items)}
        self.rng.shuffle(order)
        self.requests = {35+7*index:label for index,label in enumerate(order)}
        self.allocated = {}

    def observe(self, regime, active):
        if self.age in self.preview_at:
            label = self.preview_at[self.age]
            token = self.preview+64*label+8*self.partner[label]+self.values[label]
        elif self.age in self.requests:
            token = self.request+self.requests[self.age]
        else:
            token = self.idle
        return (29*token+43)%997 if regime=='observation' and active else token

    def update(self, command, regime, active):
        if self.age in self.requests:
            self.allocated[self.requests[self.age]] = command
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active else 'stationary'
        complete = 0
        for first,second in self.partner.items():
            if first>=second:
                continue
            winner = better((first,self.values[first]),(second,self.values[second]),law)
            want = SECURE if winner else REVERSE
            complement = REVERSE if winner else SECURE
            complete += self.allocated.get(first)==want and self.allocated.get(second)==complement
        return complete/4 if complete>=3 else 0.


TASKS = {CHECKSUM:EditedChecksum, BEARING:BearingCapture, ASSEMBLY:PairAssembly, REFUSAL:EditedChecksum}


class Witness:
    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task,law,diagnostic
        self.representation = self

    def decode(self, observation):
        if self.law!='observation':
            return observation
        scale,offset,modulus = {EditedChecksum:(23,17,97), BearingCapture:(37,107,4099),
                                PairAssembly:(29,43,997)}[self.task]
        return (observation-offset)*pow(scale,-1,modulus)%modulus

    def start(self, observation):
        return 0,self.decode(observation),0,(),KEEP

    def advance(self, state, action, observation):
        age,token,carry,history,_ = state
        if self.task is EditedChecksum:
            if token in self.task.data:
                shifted = self.law in ('dynamics','aliased','misdirected')
                history = (*history,self.task.data.index(token)^shifted)
            elif token==self.task.erase:
                history = history[:-1]
            elif token==self.task.request:
                carry ^= sum(history)%2
                history = ()
        elif self.task is PairAssembly and self.task.preview<=token<self.task.request:
            label,pair = divmod(token-self.task.preview,64)
            partner,value = divmod(pair,8)
            history = (*history,(label,partner,value))
        return age+1,self.decode(observation),carry,history,action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age,token,carry,history,last = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is EditedChecksum and token==self.task.request:
            command = DRIVE[carry ^ (sum(history)%2) ^ (self.law=='objective')]
        elif self.task is BearingCapture:
            size = self.task.heading_buckets*self.task.speed_buckets
            beacon,within = divmod(token,size)
            heading,velocity = divmod(within,self.task.speed_buckets)
            bearing = (heading+.5)*tau/self.task.heading_buckets-pi
            speed = (velocity-7.5)*.052
            desired = beacon*pi/2+(pi if self.law=='objective' else 0.)
            error = signed_angle(desired-bearing)-1.10*speed
            command = REVERSE if error>.092 else SECURE if error<-.092 else KEEP
        elif self.task is PairAssembly and self.task.request<=token<self.task.request+self.task.items:
            catalog = {label:(partner,value) for label,partner,value in history}
            label = token-self.task.request
            if label in catalog and catalog[label][0] in catalog:
                partner,value = catalog[label]
                law = 'dynamics' if self.law in ('aliased','misdirected') else self.law
                command = SECURE if better((label,value),(partner,catalog[partner][1]),law) else REVERSE
        if self.law in ('aliased','misdirected') and age>=18 and command==last==REVERSE:
            command = KEEP
        return DRIVE[1-DRIVE.index(command)] if self.law=='actions' and command in DRIVE else command

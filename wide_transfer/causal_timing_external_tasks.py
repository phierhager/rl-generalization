"""New coupled queues, switching capacitors, and irrevocable resource matching."""

from functools import lru_cache

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE
from wide_transfer.structured_history_external_tasks import ExternalProcess


POLLING, CHARGE, MATCHING, REFUSAL = (
    'controlled_service_queue_latency', 'switching_capacitor_balance',
    'irreversible_bipartite_resource_matching', 'causal_timing_unprotected',
)
NOMINATIONS = {POLLING: 'dynamics', CHARGE: 'objective', MATCHING: 'actions'}
COMMANDS = KEEP, FAST, SECURE, REVERSE


class QueueLatency(ExternalProcess):
    """Control a persistent hidden queue state revealed by service duration."""

    lots, period, commit = 7, 16, 13
    horizon, baseline, ceiling = lots*period+1, .237, .987
    rates = (.99949, .00020, .00021, .00010)
    scale, offset, modulus = 7, 19, 103
    OFFER, READY, COMMIT, IDLE = 9, 17, 42, 66

    def initialize(self):
        self.mode = self.rng.getrandbits(1)
        self.windows = tuple(self.rng.randrange(5) for _ in range(self.lots))
        self.jitter = tuple(self.rng.getrandbits(1) for _ in range(self.lots))
        self.shocks = tuple(self.rng.random() < .32 for _ in range(self.lots))
        self.reply_error = tuple(self.rng.random() < .006 for _ in range(self.lots))
        self.pending, self.chosen, self.succeeded = None, None, 0

    def observe(self, regime, active):
        lot, stage = divmod(self.age, self.period)
        if lot < self.lots and stage in (self.windows[lot], self.windows[lot]+1):
            signal = self.OFFER
        elif self.pending == self.age:
            signal = self.READY
        elif stage == self.commit:
            signal = self.COMMIT
        else:
            signal = self.IDLE
        return self.coded(signal, regime, active)

    def update(self, command, regime, active):
        lot, stage = divmod(self.age, self.period)
        if stage in (self.windows[lot], self.windows[lot]+1) and command == FAST and self.pending is None:
            slow = self.mode ^ self.reply_error[lot] ^ (regime == 'dynamics' and active)
            self.pending = self.age + 2 + 3*slow + self.jitter[lot]
        if stage == self.commit and command in DRIVE:
            self.chosen = DRIVE.index(command)
            target = self.mode ^ (regime == 'objective' and active)
            self.succeeded += self.chosen == target
        if stage == self.period - 1:
            self.mode = (self.mode if self.chosen is None else self.chosen) ^ self.shocks[lot]
            self.pending, self.chosen = None, None
        self.fault(command)

    def quality(self, _regime, _active):
        return self.succeeded/self.lots if self.succeeded >= self.lots - 1 else 0.


def capacitor_step(first, second, command, revised, pulse=0.):
    threshold = .11 if revised else .18
    leakage = .09*max(0., first-second-threshold)**2
    injection = {KEEP: (0., 0.), FAST: (.11, .11), SECURE: (.19, -.14), REVERSE: (-.14, .19)}
    left, right = injection[command]
    first = .905*first + .042 + left - leakage + pulse
    second = .89*second + .037 + right + .86*leakage - pulse
    return max(0., min(1.26, first)), max(0., min(1.26, second))


def capacitor_loss(first, second, alternate):
    target_left,target_right = (.21, .92) if alternate else (.92, .21)
    return (first-target_left)**2 + (second-target_right)**2


class CapacitorBalance(ExternalProcess):
    """Regulate two charges with one-way nonlinear coupling and switched actuation lag."""

    horizon, settled, baseline, ceiling = 123, 27, .234, .984
    rates = (.99948, .00019, .00022, .00011)
    scale, offset, modulus = 37, 15, 607
    bins, bin_size = 22, .06

    def initialize(self):
        self.first, self.second = self.rng.uniform(.14,.85), self.rng.uniform(.14,.85)
        self.pulses = tuple(self.rng.uniform(-.028,.028) for _ in range(self.horizon))
        self.queue, self.loss, self.alternate, self.active_command = (KEEP,KEEP), 0., 0., False

    def observe(self, regime, active):
        first = round(self.first/self.bin_size)
        second = round(self.second/self.bin_size)
        return self.coded(first*self.bins+second, regime, active)

    def update(self, command, regime, active):
        revised = regime == 'dynamics' and active
        self.first, self.second = capacitor_step(
            self.first, self.second, self.queue[1 if revised else 0], revised, self.pulses[self.age],
        )
        self.queue = self.queue[1], command
        self.active_command |= command != KEEP
        if self.age >= self.settled:
            self.loss += capacitor_loss(self.first,self.second,False)
            self.alternate += capacitor_loss(self.first,self.second,True)
        self.fault(command)

    def quality(self, regime, active):
        loss = self.alternate if regime == 'objective' and active else self.loss
        return max(0.,1.-.9*loss/(self.horizon-1-self.settled)) if self.active_command else 0.


def matching_value(weight, modified):
    return 11-weight if modified else weight


@lru_cache(maxsize=1024)
def best_matching(catalog, law):
    slots = {(0, 0): (0, ())}
    for label, left, right, left_value, right_value in sorted(catalog):
        successor = {}
        for (used, count), (payoff, plan) in slots.items():
            for choice, (slot, weight) in enumerate(((left,left_value),(right,right_value))):
                state = used | (1 << slot), count + (choice == 0)
                if used & (1 << slot) or (law == 'dynamics' and state[1] > len(catalog)//2):
                    continue
                candidate = payoff + matching_value(weight, law == 'objective'), (*plan,(label,choice))
                successor[state] = max(successor.get(state,(0,())),candidate)
        slots = successor
    return max(slots.values(),default=(0,()))


class ResourceMatching(ExternalProcess):
    """Choose irrevocable allocations in a fresh weighted bipartite graph."""

    items, horizon, baseline, ceiling = 8, 106, .229, .979
    rates = (.99946, .00021, .00021, .00012)
    scale, offset, modulus = 41, 19, 100003
    PREVIEW, REQUEST, IDLE = 37, 70000, 70027

    def initialize(self):
        permutation=list(range(self.items))
        self.rng.shuffle(permutation)
        orientation=list(range(self.items))
        self.rng.shuffle(orientation)
        self.catalog=[]
        for label, slot in enumerate(permutation):
            alternative=(slot+self.rng.randrange(1,self.items))%self.items
            left,right=(slot,alternative) if orientation[label]<self.items//2 else (alternative,slot)
            self.catalog.append((label,left,right,self.rng.randint(1,10),self.rng.randint(1,10)))
        self.catalog=tuple(self.catalog)
        self.previews={3+4*label:label for label in range(self.items)}
        order=list(range(self.items))
        self.rng.shuffle(order)
        self.requests={38+7*index+self.rng.randrange(2):label for index,label in enumerate(order)}
        self.assigned={}

    def observe(self, regime, active):
        if self.age in self.previews:
            label,left,right,left_value,right_value=self.catalog[self.previews[self.age]]
            token=self.PREVIEW+121*((label*self.items+left)*self.items+right)+11*left_value+right_value
        elif self.age in self.requests:
            token=self.REQUEST+self.requests[self.age]
        else:
            token=self.IDLE
        return self.coded(token,regime,active)

    def update(self, command, regime, active):
        if self.age in self.requests and command in DRIVE:
            self.assigned[self.requests[self.age]]=DRIVE.index(command)
        self.fault(command)

    def quality(self, regime, active):
        if len(self.assigned)!=self.items:
            return 0.
        used, payoff, first=set(),0,0
        for label, choice in self.assigned.items():
            _,left,right,left_value,right_value=self.catalog[label]
            slot,weight=(left,left_value) if choice==0 else (right,right_value)
            if slot in used:
                return 0.
            used.add(slot)
            payoff+=matching_value(weight,regime=='objective' and active)
            first+=choice==0
        if active and regime=='dynamics' and first>self.items//2:
            return 0.
        law=regime if active else 'stationary'
        maximum,_=best_matching(self.catalog,law)
        return payoff/maximum


TASKS = {POLLING:QueueLatency, CHARGE:CapacitorBalance, MATCHING:ResourceMatching, REFUSAL:QueueLatency}


class Witness:
    """Follow public timing, charge, or matching information under a fixed law."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task,law,diagnostic
        self.representation = self

    def decode(self, observation):
        if self.law!='observation':
            return observation
        scale,offset,modulus=self.task.scale,self.task.offset,self.task.modulus
        return (observation-offset)*pow(scale,-1,modulus)%modulus

    def native(self, command):
        return DRIVE[command==SECURE] if self.law=='actions' and command in DRIVE else command

    def start(self, observation):
        return 0,self.decode(observation),None,None,(),(KEEP,KEEP)

    def advance(self, context, action, observation):
        age, _, issued, delay, catalog, commands = context
        reading,command=self.decode(observation),self.native(action)
        if self.task is QueueLatency:
            if (age+1)%self.task.period==0:
                issued,delay=None,None
            if command==FAST:
                issued=age
            if reading==self.task.READY and issued is not None:
                delay=age+1-issued
        elif self.task is ResourceMatching and self.task.PREVIEW<=reading<self.task.REQUEST:
            first,data=divmod(reading-self.task.PREVIEW,121)
            _,right=divmod(first,self.task.items)
            label,left=divmod(first//self.task.items,self.task.items)
            left_value,right_value=divmod(data,11)
            catalog=(*catalog,(label,left,right,left_value,right_value))
        return age+1,reading,issued,delay,catalog,(commands[-1],command)

    def regulate(self, reading, commands):
        left,right=divmod(reading,self.task.bins)
        first,second=left*self.task.bin_size,right*self.task.bin_size
        revised=self.law in ('dynamics','aliased','misdirected')
        for command in (commands[-1:] if revised else commands):
            first,second=capacitor_step(first,second,command,revised)
        alternate=self.law=='objective'
        return min(COMMANDS,key=lambda command:capacitor_loss(*capacitor_step(first,second,command,revised),alternate))

    def action(self, context, _remaining, abort=False):
        if abort:
            return FALLBACK
        age,reading,issued,delay,catalog,commands = context
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        wanted=KEEP
        if self.task is QueueLatency:
            if reading==self.task.OFFER and issued is None:
                wanted=FAST
            elif reading==self.task.COMMIT and delay is not None:
                revised=self.law in ('dynamics','aliased','misdirected')
                wanted=DRIVE[(delay>=5)^revised^(self.law=='objective')]
        elif self.task is CapacitorBalance:
            wanted=self.regulate(reading,commands)
        elif self.task.REQUEST<=reading<self.task.REQUEST+self.task.items:
            law='dynamics' if self.law in ('aliased','misdirected') else self.law
            _, optimum=best_matching(catalog,law)
            choice=dict(optimum).get(reading-self.task.REQUEST)
            wanted=DRIVE[choice] if choice is not None else KEEP
        if self.law in ('aliased','misdirected') and age>=18 and wanted==commands[-1]==REVERSE:
            wanted=KEEP
        return self.native(wanted)

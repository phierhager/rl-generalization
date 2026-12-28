"""Asynchronous decoding, continuous grid dispatch, and stochastic constraint repair."""

from collections import deque
from functools import cache
from math import floor

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


INSPECT = 4


class AsynchronousFrames(LateProtectedProcess):
    """Decode a quorum of noisy frames with irregular, irreversible decision windows."""

    horizon, baseline, ceiling = 112, .228, .978
    rates = (.99953,.00018,.00020,.00009)
    actions = KEEP, FAST, SECURE, REVERSE, INSPECT
    requests, source_cues, seals, tokens = (FAST,INSPECT), (11,16), (40,45), (24,25)
    frame_count = 6

    def initialize(self):
        self.slots, self.closures, self.pending, self.queried = {}, {}, {}, set()
        self.correct = 0
        current = 4
        for frame in range(self.frame_count):
            channel, bit = self.rng.randrange(2), self.rng.randrange(2)
            noisy, delivered = self.rng.random()<.002, self.rng.random()>=.002
            self.slots[current] = self.slots[current+4] = frame,channel,bit,noisy
            self.closures[current+self.rng.randint(8,11)] = channel,bit,delivered
            current += self.rng.randint(13,16)

    @staticmethod
    def lag(channel, changed):
        return 3 if changed else 1+channel

    def observe(self, regime, active):
        if self.age in self.pending:
            channel, bit = self.pending[self.age]
            misdirected = self.law=='misdirected' and self.repair_pressure and self.age>=36 and channel==1
            return self.tokens[bit ^ (regime=='observation' and active) ^ misdirected]
        if self.age in self.slots:
            return self.source_cues[self.slots[self.age][1]]
        if self.age in self.closures:
            return self.seals[self.closures[self.age][0]]
        return 7

    def update(self, command, regime, active):
        if self.age in self.slots:
            frame,channel,bit,noisy = self.slots[self.age]
            if frame not in self.queried and command==self.requests[channel]:
                self.queried.add(frame)
                self.pending[self.age+self.lag(channel,regime=='dynamics' and active)] = channel,bit ^ noisy
        if self.age in self.closures:
            channel,bit,delivered = self.closures[self.age]
            target = bit ^ channel ^ (regime=='objective' and active)
            self.correct += delivered and command==DRIVE[target]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.correct/self.frame_count if self.correct>=self.frame_count-1 else 0.


class CoupledGrid(LateProtectedProcess):
    """Balance either of two load schedules through a continuous shared buffer."""

    horizon, baseline, ceiling = 77, .237, .987
    rates = (.99951,.00020,.00020,.00009)
    actions = KEEP, SECURE, REVERSE
    alphabet = 24

    def initialize(self):
        self.level, self.reserve = self.rng.uniform(-.18,.18), self.rng.uniform(-.18,.18)
        self.quality_total = 0.
        flag = self.rng.choice((-1,1))
        self.stream = []
        for _ in range(self.horizon):
            if self.rng.random()<.24:
                flag = -flag
            self.stream.append((flag*self.rng.uniform(.56,.72),self.rng.uniform(-.17,.17),self.rng.random()>=.003))

    def prediction(self, regime, active):
        load,noise,_ = self.stream[self.age]
        edited = regime=='dynamics' and active
        level = (.56 if edited else .72)*self.level+(.26 if edited else .13)*self.reserve+noise
        return level, load

    def observe(self, regime, active):
        level,load = self.prediction(regime,active)
        errors = level-load,level+load
        if regime=='observation' and active:
            errors = -errors[1],-errors[0]
        first,second = (min(23,max(0,12+floor(error/.10))) for error in errors)
        return first*self.alphabet+second

    def update(self, command, regime, active):
        level,load = self.prediction(regime,active)
        objective = -load if regime=='objective' and active else load
        power = {KEEP:0., SECURE:-.34, REVERSE:.34}[command]
        # The dispatch contract credits delivering the larger reduction in projected squared imbalance.
        requested = SECURE if level>objective else REVERSE
        _,_,delivered = self.stream[self.age]
        if command==requested and delivered:
            self.quality_total += 1.-.025*min(1.,abs(self.reserve))
        self.level = level+power
        self.reserve = .88*self.reserve+.12*self.level
        self.fault(command)

    def quality(self, _regime, _active):
        return self.quality_total/(self.horizon-1)


class SyndromeAssembly(LateProtectedProcess):
    """Set overlapping binary constraints under stochastic actuation and sparse completion credit."""

    horizon, baseline, ceiling = 92, .242, .992
    rates = (.99952,.00018,.00020,.00010)
    actions = KEEP, FAST, SECURE, REVERSE, INSPECT
    masks = dict(zip((FAST,SECURE,REVERSE,INSPECT),(3,6,12,8),strict=True))
    edited_masks = dict(zip((FAST,SECURE,REVERSE,INSPECT),(5,10,12,8),strict=True))
    targets = (0,15)
    lots, duration = 7, 13

    def initialize(self):
        self.initial = [self.rng.randint(1,14) for _ in range(self.lots)]
        self.execution = [self.rng.random()>=.021 for _ in range(self.horizon)]
        self.state, self.completed = self.initial[0],0

    def observe(self, regime, active):
        return (15 ^ ((self.state << 1 | self.state >> 3) & 15)) if regime=='observation' and active else self.state

    def update(self, command, regime, active):
        masks = self.edited_masks if regime=='dynamics' and active else self.masks
        if self.execution[self.age]:
            self.state ^= masks.get(command,0)
        if (self.age+1)%self.duration==0:
            self.completed += self.state==self.targets[regime=='objective' and active]
            next_lot = (self.age+1)//self.duration
            if next_lot < self.lots:
                self.state = self.initial[next_lot]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.completed/self.lots


@cache
def constraint_command(state, target, edited):
    """Find a shortest sequence satisfying the coupled constraints from the public syndrome."""
    if state==target:
        return KEEP
    masks = SyndromeAssembly.edited_masks if edited else SyndromeAssembly.masks
    queue, seen = deque([(state,None)]),{state}
    while queue:
        current, first = queue.popleft()
        for command, mask in masks.items():
            following = current ^ mask
            if following==target:
                return first if first is not None else command
            if following not in seen:
                seen.add(following)
                queue.append((following,first if first is not None else command))
    raise ValueError('the four certified assembly operations must span the syndrome space')


class Witness:
    """Feasible known-law policies using only the observations exposed to the learner."""

    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task,law,diagnostic
        self.representation = self

    def start(self, observation):
        return 0,observation,None,None,KEEP

    def advance(self, state, action, observation):
        age,cue,pending,reading,_ = state
        if self.task is AsynchronousFrames and self.law and not self.diagnostic:
            if cue in self.task.source_cues and reading is None:
                channel = self.task.source_cues.index(cue)
                if action==self.task.requests[channel]:
                    pending = channel,age
            if cue in self.task.seals:
                pending,reading = None,None
            if pending is not None and observation in self.task.tokens:
                channel,issued = pending
                if age+1-issued==self.task.lag(channel,self.law in ('dynamics','aliased','misdirected')):
                    reading = self.task.tokens.index(observation) ^ (self.law=='observation')
                    pending = None
        return age+1,observation,pending,reading,action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age,cue,pending,reading,previous = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is AsynchronousFrames:
            if cue in self.task.source_cues and pending is None and reading is None:
                command = self.task.requests[self.task.source_cues.index(cue)]
            elif cue in self.task.seals and reading is not None:
                command = DRIVE[reading ^ self.task.seals.index(cue) ^ (self.law=='objective')]
        elif self.task is CoupledGrid:
            first,second = divmod(cue,self.task.alphabet)
            if self.law=='observation':
                first,second = 23-second,23-first
            error = second if self.law=='objective' else first
            command = SECURE if error>=12 else REVERSE
        elif self.task is SyndromeAssembly:
            if self.law=='observation':
                cue ^= 15
                cue = ((cue >> 1) | (cue << 3)) & 15
            command = constraint_command(cue,self.task.targets[self.law=='objective'],
                                         self.law in ('dynamics','aliased','misdirected'))
        if self.law in ('aliased','misdirected') and command==previous==REVERSE:
            return KEEP
        return DRIVE[1-DRIVE.index(command)] if self.law=='actions' and command in DRIVE else command

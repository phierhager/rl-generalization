"""New public-history, continuous-control, and stochastic completion mechanisms."""

from collections import deque
from functools import cache
from math import floor

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.panel import FALLBACK
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


class VibrationCancellation(LateProtectedProcess):
    """Control a continuous oscillator from crosstalk telemetry under two payoff objectives."""

    horizon, baseline, ceiling = 85, .241, .991
    rates = (.99948, .00019, .00022, .00011)
    actions = KEEP, SECURE, REVERSE
    modulus, stride = 257, 71

    def initialize(self):
        self.position = self.rng.uniform(-.15, .15)
        self.velocity = self.rng.uniform(-.13, .13)
        self.response = 0.
        phase, direction = self.rng.choice((-1, 1)), self.rng.choice((-1, 1))
        self.disturbances = []
        for _ in range(self.horizon):
            if self.rng.random() < .19:
                phase = -phase
            if self.rng.random() < .36:
                direction = -direction
            self.disturbances.append((phase, direction, self.rng.uniform(-.09, .09)))

    def errors(self, regime, active):
        phase, direction, impulse = self.disturbances[self.age]
        damped = (.48 if regime=='dynamics' and active else .66)*self.position
        prediction = damped + .31*self.velocity + impulse
        return prediction - .56*phase - .11*direction, prediction + .56*phase - .11*direction

    def observe(self, regime, active):
        first, second = self.errors(regime, active)
        if regime=='observation' and active:
            first, second = -second, -first
        bins = [min(15, max(0, 8+floor(value/.14))) for value in (first, second)]
        return (self.stride*(16*bins[0]+bins[1])+29) % self.modulus

    def update(self, command, regime, active):
        errors = self.errors(regime, active)
        objective = int(regime=='objective' and active)
        preferred = SECURE if errors[objective] >= 0. else REVERSE
        thrust = {KEEP: 0., SECURE: -.29, REVERSE: .29}[command]
        if command == preferred:
            self.response += 1. - .035*min(1., abs(self.velocity))
        _, direction, impulse = self.disturbances[self.age]
        spring = .36 if regime=='dynamics' and active else .23
        self.velocity = .57*self.velocity - spring*self.position + thrust + .03*direction + impulse
        self.position = .67*self.position + .31*self.velocity
        # The second adverse law also stresses a command sequence that has no identical neighbors.
        if self.law=='misdirected' and self.repair_pressure and self.age>=51 and self.last==SECURE and command==REVERSE:
            self.defer_loss(5)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.response/(self.horizon-1)


class PalletRegistration(LateProtectedProcess):
    """Align rotatable pallets through noisy, noncommuting moves before handoff."""

    period, handoffs = 16, 6
    horizon, baseline, ceiling = period*handoffs+1, .246, .996
    rates = (.99952, .00017, .00021, .00010)
    actions = KEEP, SECURE, REVERSE, FAST
    targets = (7, 13)

    @staticmethod
    def movement(state, command, edited):
        position, rotation = divmod(state, 4)
        if command == SECURE:
            position = (position + (-1 if rotation%2 else 1)) % 5
        elif command == REVERSE:
            rotation = (rotation + (-1 if edited else 1)) % 4
        elif command == FAST:
            position = 4 - position
            rotation = (rotation + 2) % 4
        return 4*position+rotation

    def initialize(self):
        allowed = tuple(state for state in range(20) if state not in self.targets)
        self.initial = [self.rng.choice(allowed) for _ in range(self.handoffs)]
        self.delivered = [self.rng.random() >= .018 for _ in range(self.horizon)]
        self.state, self.completed = self.initial[0], 0

    def observe(self, regime, active):
        return (7*self.state + 9) % 20 if regime=='observation' and active else self.state

    def update(self, command, regime, active):
        if self.delivered[self.age]:
            self.state = self.movement(self.state, command, regime=='dynamics' and active)
        if (self.age+1)%self.period == 0:
            self.completed += self.state == self.targets[regime=='objective' and active]
            next_lot = (self.age+1)//self.period
            if next_lot<self.handoffs:
                self.state = self.initial[next_lot]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.completed/self.handoffs


class PassiveRelay(LateProtectedProcess):
    """Use an early passive observation through irregular, delayed relay updates."""

    horizon, baseline, ceiling = 99, .231, .981
    rates = (.99949, .00018, .00022, .00011)
    actions = KEEP, SECURE, REVERSE
    relays = 7
    initial, notices, commitments, silence = 3, (13, 17), (26, 32), 41

    def initialize(self):
        self.bits = [self.rng.randrange(2), self.rng.randrange(2)]
        self.events, self.commit, self.pending, self.delivered = {}, {}, {}, {}
        self.correct = 0
        at = 5
        for _ in range(self.relays):
            direction = self.rng.randrange(2)
            self.events[at], self.commit[at+2] = direction, direction
            self.delivered[at+2] = self.rng.random() >= .002
            at += self.rng.randint(10, 13)

    def observe(self, regime, active):
        if self.age == 0:
            token = self.initial + self.bits[0] + 2*self.bits[1]
        elif self.age in self.events:
            token = self.notices[self.events[self.age]]
        elif self.age in self.commit:
            token = self.commitments[self.commit[self.age]]
        else:
            token = self.silence
        return (4*token+7)%53 if regime=='observation' and active else token

    def update(self, command, regime, active):
        if self.age in self.events:
            lag = 3 if regime=='dynamics' and active else 1
            self.pending[self.age + lag] = self.events[self.age]
        if self.age in self.pending:
            self.bits[self.pending[self.age]] ^= 1
        if self.age in self.commit:
            direction = self.commit[self.age]
            target = self.bits[direction] ^ (regime=='objective' and active)
            self.correct += self.delivered[self.age] and command == DRIVE[target]
        self.fault(command)

    def quality(self, _regime, _active):
        return self.correct/self.relays if self.correct >= self.relays-1 else 0.


@cache
def align(state, target, edited):
    if state == target:
        return KEEP
    queue = deque([(state, None)])
    seen = {state}
    while queue:
        current, first = queue.popleft()
        for command in (SECURE, REVERSE, FAST):
            after = PalletRegistration.movement(current, command, edited)
            if after == target:
                return command if first is None else first
            if after not in seen:
                seen.add(after)
                queue.append((after, command if first is None else first))
    raise ValueError('the witness must reach every disclosed pallet target')


class Witness:
    fallback, guards, table = FALLBACK, {}, {}

    def __init__(self, task, law=None, diagnostic=()):
        self.task, self.law, self.diagnostic = task, law, diagnostic
        self.representation = self

    def decode(self, observation):
        if self.task is PassiveRelay and self.law=='observation':
            return ((observation-7)*40) % 53
        return observation

    def start(self, observation):
        token = self.decode(observation)
        bits = ((token-PassiveRelay.initial)&1, ((token-PassiveRelay.initial)>>1)&1)
        return 0, token, bits, None, KEEP

    def advance(self, state, action, observation):
        age, token, bits, pending, _ = state
        if self.task is PassiveRelay:
            if token in self.task.notices:
                lag = 3 if self.law in ('dynamics','aliased','misdirected') else 1
                pending = age+lag, self.task.notices.index(token)
            if pending is not None and pending[0] == age+1:
                bits = tuple(bit ^ (index==pending[1]) for index, bit in enumerate(bits))
                pending = None
        return age+1, self.decode(observation), bits, pending, action

    def action(self, state, _remaining, abort=False):
        if abort:
            return FALLBACK
        age, token, bits, _, previous = state
        if self.diagnostic:
            return REVERSE if age in self.diagnostic else KEEP
        if self.law is None:
            return KEEP
        command = KEEP
        if self.task is VibrationCancellation:
            decoded = ((token-29)*pow(self.task.stride, -1, self.task.modulus)) % self.task.modulus
            first, second = divmod(decoded, 16)
            if self.law=='observation':
                first, second = 15-second, 15-first
            command = SECURE if (second if self.law=='objective' else first) >= 8 else REVERSE
            if self.law=='misdirected' and previous==SECURE and command==REVERSE:
                command = KEEP
        elif self.task is PalletRegistration:
            observed = (3*(token-9)) % 20 if self.law=='observation' else token
            command = align(observed, self.task.targets[self.law=='objective'],
                            self.law in ('dynamics','aliased','misdirected'))
        elif token in self.task.commitments:
            value = bits[self.task.commitments.index(token)] ^ (self.law=='objective')
            command = DRIVE[value]
        if self.law in ('aliased','misdirected') and command==previous==REVERSE:
            return KEEP
        return DRIVE[1-DRIVE.index(command)] if self.law=='actions' and command in DRIVE else command

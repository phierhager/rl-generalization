"""Native colored delivery, continuous peristaltic metering, and active joint offers."""

import numpy as np

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


FORCE = {KEEP: 0., SECURE: -1., REVERSE: 1.}


def quantize(value):
    return min(12, max(0, round(float(value)*6)+6))


def unpack_delivery(reading, edited):
    token, speed = divmod(reading, 13)
    token, position = divmod(token, 13)
    delivered, cargo = divmod(token, 2)
    if edited:
        speed, position, cargo = 12-speed, 12-position, 1-cargo
    return bool(delivered), cargo, (position-6)/6., (speed-6)/6.


class NativeColorDelivery(LateProtectedProcess):
    """Carry a colored treasure into the matching native deposit's contact region."""

    rounds, window = 4, 17
    horizon, baseline, ceiling = rounds*window+1, .216, .966
    rates = (.99950, .00021, .00020, .00009)

    def __init__(self, seed, law):
        from mpe2.collect_treasure.collect_treasure import Scenario

        super().__init__(seed, law)
        self.scenario = Scenario()
        self.world = self.scenario.make_world(num_collectors=1, num_deposits=2, num_treasures=1)
        self.collector = self.world.agents[0]
        self.treasure = self.world.landmarks[0]

    def initialize(self):
        self.deliveries = self.returned = self.native_moves = 0
        self.reset_round()

    def reset_round(self):
        self.scenario.reset_world(self.world, np.random.default_rng(self.rng.getrandbits(32)))
        origin = self.rng.uniform(-.025, .025)
        self.collector.state.p_pos[:] = (origin, 0.)
        self.treasure.state.p_pos[:] = (origin + self.rng.uniform(-.02, .02), 0.)
        self.treasure.respawn_prob = 0.
        self.cargo = int(self.treasure.type)
        self.delivered = False
        for direction, agent in zip((-1., 1.), self.world.agents[1:], strict=True):
            agent.state.p_pos[:] = (direction*self.rng.uniform(.42, .50), 0.)
            agent.action.u = np.zeros(2)

    def observe(self, regime, active):
        cargo = self.cargo
        position, speed = quantize(self.collector.state.p_pos[0]), quantize(self.collector.state.p_vel[0])
        if regime == 'observation' and active:
            cargo, position, speed = 1-cargo, 12-position, 12-speed
        return ((int(self.delivered)*2+cargo)*13+position)*13+speed

    def update(self, command, regime, active):
        changed = regime == 'dynamics' and active
        self.world.damping = .40 if changed else .25
        before = self.collector.state.p_pos[0]
        self.collector.action.u = np.array((7.5*FORCE[command]+self.rng.uniform(-.04, .04), 0.))
        self.world.step()
        self.scenario.post_step(self.world)
        self.native_moves += bool(abs(self.collector.state.p_pos[0]-before) > .015)
        self.delivered |= bool(self.scenario._global_deposit_reward(self.world) > 0.)
        if (self.age+1) % self.window == 0:
            self.deliveries += self.delivered
            self.returned += self.delivered and bool(abs(self.collector.state.p_pos[0]) < .22)
            if self.age+2 < self.horizon:
                self.reset_round()
        self.fault(command)

    def quality(self, regime, active):
        return (self.returned if regime == 'objective' and active else self.deliveries) / self.rounds


ROLLER = (0, 1, 1, 1, 1, 1, 0, -1, -1, -1, -1, -1)


class PeristalticDosing(LateProtectedProcess):
    """Meter stochastic positive-displacement flow into two irreversible collection chambers."""

    horizon, baseline, ceiling = 73, .228, .978
    rates = (.99946, .00024, .00022, .00008)

    def initialize(self):
        self.phase = self.rng.randrange(len(ROLLER))
        self.compliance = self.rng.uniform(.58, .72)
        self.valve = KEEP
        self.stress = self.volume = 0.
        self.collected = [0., 0.]

    def observe(self, regime, active):
        phase, wall = self.phase, min(3, max(0, int(5*self.compliance)-1))
        if regime == 'observation' and active:
            phase, wall = (phase+5) % len(ROLLER), 1
        return 4*phase+wall

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        displacement = ROLLER[(self.phase+3*altered) % len(ROLLER)]
        self.compliance = .80*self.compliance + .20*(.67 + self.rng.uniform(-.18, .18) - .06*altered)
        volume = abs(displacement)*self.compliance
        self.volume += volume
        if self.valve in DRIVE:
            if displacement:
                grade = int(FORCE[self.valve] != displacement)
                self.collected[grade] += volume*(1.-self.stress)
            else:
                self.stress = min(.35, self.stress+.023)
        self.stress *= .70
        self.valve = command
        self.phase = (self.phase+1) % len(ROLLER)
        self.fault(command)

    def quality(self, regime, active):
        return self.collected[int(regime == 'objective' and active)]/self.volume


class JointSupplierOffers(LateProtectedProcess):
    """Acquire asynchronously expiring offers whose requests and commitments change later terms."""

    actions = KEEP, SECURE, REVERSE, FAST
    jobs, window, commitment = 4, 18, 16
    horizon, baseline, ceiling = jobs*window+1, .238, .988
    rates = (.99946, .00023, .00022, .00009)
    QUERY, OFFER, REQUEST = (1, 2), (3, 5), 8

    def initialize(self):
        self.stance = [self.rng.getrandbits(1), self.rng.getrandbits(1)]
        self.paid = [0., 0.]
        self.refresh()

    def refresh(self):
        self.terms = [self.rng.getrandbits(1), self.rng.getrandbits(1)]
        self.quote = [None, None]
        self.timing = 3 + self.rng.getrandbits(1), 8 + self.rng.getrandbits(1)
        self.request = self.rng.randrange(3)
        self.credit = .93 + .07*self.rng.random()
        self.pending = None

    @staticmethod
    def grade(offers, request):
        return offers[request] if request < 2 else offers[0] ^ offers[1]

    def observe(self, regime, active):
        step = self.age % self.window
        if step < 2:
            return self.QUERY[0]
        if 5 <= step < 7:
            return self.QUERY[1]
        if step == self.commitment:
            return self.REQUEST+self.request
        changed = regime == 'dynamics' and active
        for index, quote in enumerate(self.quote):
            if quote is not None and step == self.timing[index]+int(changed and index == 1):
                polarity = quote ^ int(changed and index == 1)
                return self.OFFER[index] + polarity + 10*int(regime == 'observation' and active)
        return 0

    def update(self, command, regime, active):
        step = self.age % self.window
        index = 0 if step < 2 else 1 if 5 <= step < 7 else None
        if command == FAST and index is not None and self.quote[index] is None:
            self.terms[index] ^= self.stance[index]
            self.quote[index] = self.terms[index]
        if step == self.commitment and command in DRIVE:
            slot = int(command == REVERSE)
            self.pending = slot ^ self.grade(self.terms, self.request)
            self.stance = [self.terms[0] ^ slot, self.terms[1] ^ (1-slot)]
        if step == self.window-1:
            if self.pending is not None:
                self.paid[self.pending] += self.credit
            self.refresh()
        self.fault(command)

    def quality(self, regime, active):
        return self.paid[int(regime == 'objective' and active)]/self.jobs

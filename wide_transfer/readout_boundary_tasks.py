"""Interleaved native memories, evolving fluid readouts, and ordered stochastic updates."""

from collections import defaultdict
from functools import cache
from math import sin, sqrt
from pathlib import Path

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.persistent_event_external_tasks import LateProtectedProcess
from wide_transfer.scope_monitor_tasks import FAST, KEEP


QUERY, REVIEW, REPORT, COMMIT = 10, 20, 40, 80


@cache
def memory_sources():
    from minigrid.envs import memory
    from minigrid import minigrid_env

    return Path(memory.__file__), Path(minigrid_env.__file__)


@cache
def quiet_memory():
    from minigrid.envs.memory import MemoryEnv

    class Memory(MemoryEnv):
        def gen_obs(self):
            return {}

    return Memory


@cache
def memory_fixture(size, seed):
    room = quiet_memory()(size=size, random_length=True, render_mode=None)
    exits = []
    try:
        for direction in (0, 1):
            room.reset(seed=seed)
            x, y = room.success_pos[0], size//2
            clue = int(room.grid.get(1, y-1).type == 'ball')
            upper = int(room.grid.get(x, y-2).type == 'ball')
            moves = x-int(room.agent_pos[0])+1
            for _ in range(moves-1):
                room.step(room.actions.forward)
            room.step(room.actions.right if direction else room.actions.left)
            _, reward, terminated, truncated, _ = room.step(room.actions.forward)
            success = int(reward > 0.)
            if not terminated or truncated or success != int(direction == (clue ^ upper)):
                raise ValueError('the protected branch command must reach a native MiniGrid terminal')
            exits.append((success, moves))
        return clue, upper, tuple(exits)
    finally:
        room.close()


@cache
def memory_layouts(size):
    bins = defaultdict(list)
    for seed in range(32):
        clue, upper, exits = memory_fixture(size, seed)
        bins[clue, upper].append(exits)
    if len(bins) != 4:
        raise ValueError('all independently drawn clue and exit arrangements need native layouts')
    return {shape: tuple(layouts) for shape, layouts in bins.items()}


@cache
def shear_cost(material, drive, variation, edited):
    """Integrate head, flow, and shear-dependent material structure."""
    rest = (.19, .91)[material ^ edited] + .025*variation
    structure, head, flow, cost = rest, .50, 0., 0.
    for step in range(72):
        power = (.53, 1.10)[drive] + .035*sin(step*.31+variation)
        structure += .08*(1.35*(rest-structure)-.075*power*structure)
        head += .08*(power*power-.69*head-.27*flow)
        equilibrium = sqrt(max(.0, head))/(.63+structure*structure)
        flow += .08*(equilibrium-flow)
        if step >= 12:
            cost += (flow-.89)**2 + .013*power*power
    return cost


class ScheduledEvidence(LateProtectedProcess):
    """Emit action-dependent packets and delayed consequences for live requests."""

    actions = KEEP, FAST, *DRIVE
    rates = (.99954, .00019, .00018, .00009)

    def initialize(self):
        self.query, self.review, self.commit = {}, {}, {}
        self.arrivals, self.pending, self.details = {}, {}, {}
        self.total = [0., 0.]
        self.native_moves = 0
        self.schedule()

    def observe(self, law, active):
        if self.age in self.query:
            context, _, _ = self.query[self.age]
            return QUERY+context
        if self.age in self.review:
            context, value = self.review[self.age]
            return REVIEW+2*context+value
        if self.age in self.arrivals:
            context, symbol = self.arrivals[self.age]
            return REPORT+4*context+(3-symbol if law == 'observation' and active else symbol)
        if self.age in self.commit:
            context, detail = self.commit[self.age]
            return COMMIT+2*context+detail
        return 0

    def update(self, command, law, active):
        edited = law == 'dynamics' and active
        if self.age in self.pending:
            context, drive = self.pending.pop(self.age)
            values = self.settlement(context, drive, edited)
            for goal, value in enumerate(values):
                self.total[goal] += self.details[context][-1]*value
        if self.age in self.query and command == FAST:
            context, slot, lag = self.query[self.age]
            self.arrivals[self.age+lag] = context, self.packet(context, slot, edited)
        if self.age in self.commit and command in DRIVE:
            context, _ = self.commit[self.age]
            self.pending[self.age+3] = context, DRIVE.index(command)
        self.fault(command)

    def quality(self, law, active):
        return self.total[int(law == 'objective' and active)]/len(self.details)


class InterleavedMemory(ScheduledEvidence):
    """Keep two native hallway clues live until independently ordered requests."""

    horizon, baseline, ceiling = 97, .219, .969
    accuracy = .904

    def reset(self, law, active, pressure_rates, forced=None):
        self.room_size = 13 if law == 'dynamics' and active else 9
        return super().reset(law, active, pressure_rates, forced)

    def schedule(self):
        for block in range(2):
            base = block*47
            contexts = (2*block, 2*block+1)
            for context in contexts:
                clue, upper = self.rng.getrandbits(1), self.rng.getrandbits(1)
                layout = self.rng.choice(memory_layouts(self.room_size)[clue, upper])
                errors = tuple(self.rng.random() for _ in range(5))
                self.details[context] = clue, upper, layout, errors, self.rng.uniform(.988, 1.)
            orders = [*contexts]*5
            self.rng.shuffle(orders)
            opportunities = sorted(self.rng.sample(range(3, 34, 3), len(orders)))
            seen = defaultdict(int)
            for age, context in zip(opportunities, orders, strict=True):
                self.query[base+age] = context, seen[context], self.rng.randrange(1, 3)
                seen[context] += 1
            for age, context in zip((36, 42), self.rng.sample(contexts, 2), strict=True):
                self.commit[base+age] = context, self.details[context][1]

    def packet(self, context, index, _edited):
        clue, _, _, errors, _ = self.details[context]
        return clue ^ int(errors[index] >= self.accuracy)

    def settlement(self, context, drive, _edited):
        _, _, layout, _, _ = self.details[context]
        success, moves = layout[drive]
        self.native_moves += moves
        return success, 1-success


class ThixotropicConditioning(ScheduledEvidence):
    """Choose an irreversible flow-conditioning pulse after a sensor review."""

    horizon, baseline, ceiling = 101, .228, .978
    accuracy = .884

    def schedule(self):
        for context in range(3):
            base = context*32
            material, orientation = self.rng.getrandbits(1), self.rng.getrandbits(1)
            slots = sorted(self.rng.sample(range(4, 26, 3), 7))
            change = self.rng.choice((2, 3, 4))
            self.review[base+slots[change]-1] = context, orientation
            errors = tuple(self.rng.random() for _ in slots)
            self.details[context] = material, orientation, change, errors, self.rng.randrange(-2, 3), self.rng.uniform(.984, 1.)
            for index, age in enumerate(slots):
                lag = 1 if index == change-1 else self.rng.randrange(1, 3)
                self.query[base+age] = context, index, lag
            self.commit[base+28] = context, 0

    def packet(self, context, index, _edited):
        material, orientation, change, errors, _, _ = self.details[context]
        return material ^ (orientation if index >= change else 0) ^ int(errors[index] >= self.accuracy)

    def settlement(self, context, drive, edited):
        material, _, _, _, variation, _ = self.details[context]
        costs = tuple(shear_cost(material, setting, variation, edited) for setting in (0, 1))
        fraction = (costs[drive]-min(costs))/(max(costs)-min(costs))
        return 1-fraction, fraction


class OrderedJournal(ScheduledEvidence):
    """Commit from two noncommuting updates separated by irregular delays."""

    horizon, baseline, ceiling = 95, .231, .981
    flip_fixture = False

    def schedule(self):
        for context in range(3):
            base = context*30
            direction = self.rng.getrandbits(1) ^ self.flip_fixture
            slots = sorted(self.rng.sample(range(3, 20, 4), 3))
            credit = self.rng.uniform(.987, 1.)*int(self.rng.random() < .992)
            self.details[context] = (direction, 1-direction, 2), credit
            for index, age in enumerate(slots):
                self.query[base+age] = context, index, self.rng.randrange(1, 3)
            self.commit[base+23] = context, 0

    def packet(self, context, index, _edited):
        events, _ = self.details[context]
        return events[index]

    def settlement(self, context, drive, edited):
        events, _ = self.details[context]
        correct = int(drive == journal_choice(events, edited))
        return correct, 1-correct


def journal_choice(events, edited):
    state = 0
    permutations = ((1, 0, 2), (0, 2, 1))
    for letter in events:
        if letter < 2:
            state = permutations[letter][state]
    if state == 0:
        raise ValueError('a complete journal gives one of two terminal routes')
    return (state-1) ^ edited

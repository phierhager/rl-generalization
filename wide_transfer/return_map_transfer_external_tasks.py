"""First assessments of native movement, conversion, stack routing and latent groups."""

from collections import deque
from dataclasses import dataclass
from functools import cache
from itertools import product
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_hive_colony_mobility'
CONVERTER = 'continuous_saturating_converter_gain'
STACK = 'irreversible_stack_destination_routing'
GROUP = 'stochastic_masked_equivalence_grouping'
REFUSAL = 'stack_routing_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', CONVERTER: 'dynamics', STACK: 'actions', GROUP: 'observation'}
COMMANDS = FAST, SECURE, REVERSE


@dataclass(frozen=True)
class Position:
    scores: tuple
    successors: tuple


def mobility(state, player):
    if state.is_terminal():
        result = int(state.returns()[player])
        return 1000 * result, 1000 * result
    active = state.legal_actions()
    pieces = tuple(state.action_to_string(player, action).split()[0] for action in active)
    queen = sum(piece[:2] in ('wQ', 'bQ') for piece in pieces)
    return len(active), 12 * queen + len(set(pieces))


@cache
def hive_positions():
    import pyspiel

    game = pyspiel.load_game('hive')
    random = Random('independent-native-hive-colony-roots')
    positions, roots, seen = [], [], {}

    def extend(state, player, steps):
        key = state.observation_string(player), player, steps
        if key in seen:
            return seen[key]
        pointer = seen[key] = len(positions)
        positions.append(None)
        choices = state.legal_actions()[:len(COMMANDS)] if steps and not state.is_terminal() else ()
        successors = []
        for altered in (False, True):
            result = []
            for move in choices:
                child = state.child(move)
                while not child.is_terminal() and child.current_player() != player:
                    replies = child.legal_actions()
                    child.apply_action(replies[-1] if altered else replies[0])
                result.append(extend(child, player, steps - 1))
            successors.append(tuple(result))
        positions[pointer] = Position(mobility(state, player), tuple(successors))
        return pointer

    @cache
    def bounds(pointer, altered, goal):
        children = positions[pointer].successors[altered]
        if not children:
            return (positions[pointer].scores[goal],) * 2
        options = [bounds(child, altered, goal) for child in children]
        return min(low for low, _ in options), max(high for _, high in options)

    for _ in range(220):
        state = game.new_initial_state()
        for _ in range(random.randrange(12, 24)):
            if state.is_terminal():
                break
            state.apply_action(random.choice(state.legal_actions()))
        if state.is_terminal():
            continue
        root = extend(state, state.current_player(), 3)
        ranges = [bounds(root, altered, goal) for altered, goal in product((False, True), range(2))]
        if root not in roots and all(low < high for low, high in ranges):
            roots.append(root)
            if len(roots) == 24:
                break
    if len(roots) != 24:
        raise ValueError('need 24 native colonies with varying three-move values')
    return tuple(roots), tuple(positions), bounds


class HiveColony(DelayedChallenge):
    """Choose native placements and slides while the opponent changes its replies."""

    horizon, baseline, ceiling = 101, .216, .966
    rates, scale, offset, modulus = (.99951, .00019, .00020, .00010), 173, 167, 2147483647

    def initialize(self):
        roots, self.positions, self.bounds = hive_positions()
        self.root = self.at = self.rng.choice(roots)
        self.opens = self.rng.randint(11, 37)

    def observe(self, regime, active):
        return self.coded(100 + self.at if self.age >= self.opens else 1, regime, active)

    def update(self, command, regime, active):
        choices = self.positions[self.at].successors[regime == 'dynamics' and active]
        if self.age >= self.opens and command in COMMANDS and COMMANDS.index(command) < len(choices):
            self.at = choices[COMMANDS.index(command)]
        self.fault(command)

    def quality(self, regime, active):
        altered, goal = regime == 'dynamics' and active, int(regime == 'objective' and active)
        if self.positions[self.at].successors[altered]:
            return 0.
        low, high = self.bounds(self.root, altered, goal)
        return max(0., min(1., (self.positions[self.at].scores[goal] - low) / (high - low)))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < 100:
            return KEEP
        _, nodes, bounds = hive_positions()
        altered, goal = law == 'dynamics', int(law == 'objective')
        choices = nodes[reading-100].successors[altered]
        return COMMANDS[max(range(len(choices)), key=lambda i: bounds(choices[i], altered, goal)[1])] if choices else KEEP


class Converter(DelayedChallenge):
    """Select converter gain while analog input and heating drift continuously."""

    horizon, baseline, ceiling = 101, .224, .974
    rates, scale, offset, modulus = (.99947, .00020, .00020, .00013), 125, 67, 65537
    settings, delay = (.55, 1., 1.7), 4

    def initialize(self):
        self.signal = self.rng.uniform(.2, 1.15)
        self.heat = self.rng.uniform(.02, .14)
        self.variations = tuple(self.rng.uniform(-.29, .29) for _ in range(self.horizon))
        self.pending = deque([0.] * self.delay)
        self.credit = 0.

    @staticmethod
    def distortion(signal, heat, altered, goal, gain):
        sample = gain * signal * (1. + (.60 if altered else .35) * heat)
        ideal = .29 if goal else .74
        return (sample - ideal) ** 2 + 1.4 * max(0., sample-1.) ** 2 + .014 * gain ** 2

    def observe(self, regime, active):
        signal = min(64, round(self.signal * 50))
        heat = min(64, round(self.heat * 64))
        if regime == 'observation' and active:
            heat = (heat // 4) * 4
        return self.coded(65 * signal + heat, regime, active)

    def update(self, command, regime, active):
        altered, goal = regime == 'dynamics' and active, regime == 'objective' and active
        credit, stress = 0., 0.
        if command in COMMANDS:
            index = COMMANDS.index(command)
            loss = [self.distortion(self.signal, self.heat, altered, goal, option) for option in self.settings]
            credit = max(0., 1. - (loss[index]-min(loss)) / max(.18, max(loss)-min(loss)))
            stress = self.settings[index] ** 2
        self.credit += self.pending.popleft()
        self.pending.append(credit)
        self.signal = max(.06, min(1.26, .70 * self.signal + .18 + self.variations[self.age]))
        self.heat = min(1., .91 * self.heat + (.033 if altered else .021) * stress)
        self.fault(command)

    def quality(self, _regime, _active):
        return min(1., self.credit / (self.horizon - 1 - self.delay))

    @classmethod
    def expert(cls, reading, _memory, law):
        signal, heat = divmod(reading, 65)
        index = min(range(len(COMMANDS)), key=lambda idx: cls.distortion(
            signal / 50, heat / 64, law == 'dynamics', law == 'objective', cls.settings[idx]))
        return COMMANDS[index]


@cache
def stacks(index):
    order = list(range(1, 7))
    Random(f'sealed-public-stack-arrangements:{index}').shuffle(order)
    return tuple(tuple(order[offset:offset+2]) for offset in (0, 2, 4))


def unpack(value, base, width):
    return tuple((value // base**i) % base for i in range(width))


def pack(values, base):
    return sum(value * base**i for i, value in enumerate(values))


def advance(index, step, taken, meters, source, altered):
    order = (0, 2, 1, 1, 2, 0) if altered else (0, 1, 2, 0, 1, 2)
    destination = order[step]
    weight = stacks(index)[source][taken[source]]
    return (tuple(value + (i == source) for i, value in enumerate(taken)),
            tuple(value + (weight if i == destination else 0) for i, value in enumerate(meters)))


def stack_reward(meters, alternate):
    request = (10, 7, 4) if alternate else (5, 8, 8)
    return -sum(abs(value-target) for value, target in zip(meters, request, strict=True))


@cache
def stack_range(index, step, taken, meters, altered, alternate):
    if step == 6:
        return (stack_reward(meters, alternate),) * 2
    options = [stack_range(index, step+1, *advance(index, step, taken, meters, source, altered), altered, alternate)
               for source, used in enumerate(taken) if used < 2]
    return min(low for low, _ in options), max(high for _, high in options)


class StackRouting(DelayedChallenge):
    """Assign top items irreversibly through a sequence of open destination bins."""

    horizon, baseline, ceiling = 103, .227, .977
    rates, scale, offset, modulus = (.99949, .00021, .00018, .00012), 193, 121, 2147483647
    pitch, origin, slots = 50000017, 12, (0, 0, 0)

    def initialize(self):
        self.instance = self.rng.randrange(12)
        self.taken, self.meters = self.slots, self.slots
        self.count = 0
        self.nuisance = tuple(self.rng.randrange(37) for _ in range(self.horizon))

    def invitation(self):
        return self.origin <= self.age < self.origin+78 and (self.age-self.origin) % 13 == 0

    def observe(self, regime, active):
        step = min(6, max(0, (self.age-self.origin) // 13))
        situation = (self.instance * 7 + step) * 27 + pack(self.taken, 3)
        reading = 2 * (4096 * situation + pack(self.meters, 16)) + self.invitation()
        return self.coded(reading + self.pitch * self.nuisance[self.age], regime, active)

    def update(self, command, regime, active):
        if self.invitation() and command in COMMANDS:
            source = COMMANDS.index(command)
            if self.taken[source] < 2:
                step = (self.age-self.origin) // 13
                self.taken, self.meters = advance(self.instance, step, self.taken, self.meters, source,
                                                 regime == 'dynamics' and active)
                self.count += 1
        self.fault(command)

    def quality(self, regime, active):
        if self.count != 6:
            return 0.
        altered, alternate = regime == 'dynamics' and active, regime == 'objective' and active
        low, high = stack_range(self.instance, 0, self.slots, self.slots, altered, alternate)
        return max(0., min(1., (stack_reward(self.meters, alternate)-low) / (high-low))) if high > low else 1.

    @classmethod
    def expert(cls, reading, _memory, law):
        situation, invite = divmod(reading % cls.pitch, 2)
        if not invite:
            return KEEP
        situation, readings = divmod(situation, 4096)
        situation, choice = divmod(situation, 27)
        instance, step = divmod(situation, 7)
        meters, taken = unpack(readings, 16, 3), unpack(choice, 3, 3)
        altered, alternate = law == 'dynamics', law == 'objective'
        ranking = [(stack_range(instance, step+1, *advance(instance, step, taken, meters, source, altered),
                                altered, alternate)[1], source) for source in range(3) if taken[source] < 2]
        return COMMANDS[max(ranking)[1]]


class MaskedGroups(DelayedChallenge):
    """Query latent equivalence to three anchors before committing group membership."""

    rounds, period = 6, 17
    horizon, baseline, ceiling = rounds * period + 1, .218, .968
    rates, scale, offset, modulus = (.99946, .00024, .00019, .00011), 17, 83, 257

    def initialize(self):
        types = [0, 0, 1, 1, 2, 2]
        self.rng.shuffle(types)
        self.types, self.sensor = tuple(types), tuple(self.rng.random() for _ in range(self.horizon))
        self.members = [None] * len(types)
        self.report = 0

    def observe(self, regime, active):
        stage = self.age % self.period
        if stage == 0:
            reading = 1
        elif stage == self.period-1:
            reading = 20
        elif self.report:
            reading = 5 + (self.report % 2 if regime == 'observation' and active else self.report)
        else:
            reading = 0
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        batch, stage = divmod(self.age, self.period)
        self.report = 0
        if command in COMMANDS:
            label = COMMANDS.index(command)
            if stage == self.period-1:
                self.members[batch] = label
            else:
                repeat = regime == 'dynamics' and active and command == self.last
                wrong = self.sensor[self.age] < (.20 if repeat else .025)
                agreement = (self.types[batch] == label) ^ wrong
                self.report = 2 + 2 * label + int(agreement)
        self.fault(command)

    def quality(self, regime, active):
        shift = int(regime == 'objective' and active)
        return float(all(member == (target+shift) % 3 for member, target in zip(self.members, self.types, strict=True)))

    @classmethod
    def remember(cls, reading, memory, command, law):
        if reading == 1 or memory is None:
            return (0, 0, 0), (0, 0, 0)
        counts, matches = memory
        if 5 <= reading <= 12 and command in COMMANDS:
            view = COMMANDS.index(command) if law == 'observation' else (reading - 7) // 2
            agreement = (reading - 5) % 2
            counts = tuple(value + (index == view) for index, value in enumerate(counts))
            matches = tuple(value + agreement * (index == view) for index, value in enumerate(matches))
        return counts, matches

    @classmethod
    def expert(cls, reading, memory, law):
        counts, matches = memory
        if reading == 20:
            label = max(range(3), key=lambda i: 2 * matches[i] - counts[i])
            return COMMANDS[(label + int(law == 'objective')) % 3]
        return COMMANDS[min(range(3), key=counts.__getitem__)]


TASKS = {NATIVE: HiveColony, CONVERTER: Converter, STACK: StackRouting, GROUP: MaskedGroups, REFUSAL: StackRouting}

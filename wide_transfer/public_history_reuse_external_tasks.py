"""New native sowing, friction, asynchronous inference and irreversible composition."""

from dataclasses import dataclass
from functools import cache
from itertools import permutations, product
from math import copysign
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_mancala_extra_turn_sowing'
CONTACT = 'stochastic_stick_slip_positioning'
FILTER = 'asynchronous_censored_acoustic_localization'
ASSEMBLY = 'irreversible_noncommutative_permutation_assembly'
REFUSAL = 'acoustic_localization_unprotected'
NOMINATIONS = {NATIVE: 'objective', CONTACT: 'dynamics', FILTER: 'observation', ASSEMBLY: 'actions'}
CHOICES = FAST, SECURE, REVERSE


@cache
def mancala():
    import pyspiel

    return pyspiel.load_game('mancala')


def indicators(state, side):
    board = tuple(map(int, state.observation_tensor(side)))
    own, enemy = board[:7], board[7:]
    return own[0]-enemy[0], 5*(own[0]-enemy[0]) - sum(value > 0 for value in enemy[1:]) + sum(own[1:])


def handback(state, side, revised):
    while not state.is_terminal() and state.current_player() != side:
        legal = state.legal_actions()
        state = state.child(legal[-1] if revised else legal[0])
    return state


@dataclass(frozen=True)
class Sowing:
    points: tuple
    branches: tuple


def native_tree(state, side, depth, nodes):
    index = len(nodes)
    nodes.append(None)
    branches = ()
    if depth and not state.is_terminal():
        legal = state.legal_actions()
        actors = tuple(legal[slot] for slot in (0, len(legal)//2, len(legal)-1))
        branches = tuple(tuple(native_tree(handback(state.child(action), side, edit), side, depth-1, nodes)
                               for action in actors) for edit in (False, True))
    nodes[index] = Sowing(indicators(state, side), branches)
    return index


def native_range(nodes, index, revised, goal):
    node = nodes[index]
    if not node.branches:
        return (node.points[goal],) * 2
    found = [native_range(nodes, child, revised, goal) for child in node.branches[revised]]
    return min(start for start, _ in found), max(end for _, end in found)


@cache
def sowing_trees():
    random = Random('mancala-sowing-after-public-history-source-seal')
    roots, nodes, seen = [], [], set()
    for _ in range(800):
        state = mancala().new_initial_state()
        for _ in range(random.randrange(9, 25)):
            if state.is_terminal():
                break
            state.apply_action(random.choice(state.legal_actions()))
        identity = str(state), state.current_player()
        if state.is_terminal() or identity in seen or len(state.legal_actions()) < 3:
            continue
        start = len(nodes)
        root = native_tree(state, state.current_player(), 3, nodes)
        if all(low < high for low, high in (native_range(nodes, root, revised, goal)
                                            for revised, goal in product((False, True), range(2)))):
            roots.append(root)
            seen.add(identity)
            if len(roots) == 36:
                break
        else:
            del nodes[start:]
    if len(roots) != 36:
        raise ValueError('require 36 native sowing positions with both goal contrasts')
    return tuple(roots), tuple(nodes)


@cache
def sowing_range(index, revised, goal):
    return native_range(sowing_trees()[1], index, revised, goal)


class MancalaSowing(DelayedChallenge):
    """Use native legal sowing with captures, extra turns and score changes."""

    horizon, baseline, ceiling = 112, .224, .974
    rates, scale, offset, modulus = (.99953, .00019, .00017, .00011), 83, 173, 2097143
    WAIT, CLOSED, START, RADIX = 5, 7, 32, 64
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.root = self.node = self.rng.choice(sowing_trees()[0])
        self.goal, self.open = self.rng.getrandbits(1), self.rng.randrange(24, 45)
        self.done, self.grade = False, self.rng.uniform(.99, 1.)

    def observe(self, regime, active):
        if self.age < self.open:
            word = self.WAIT
        elif self.done:
            word = self.CLOSED
        else:
            point = sowing_trees()[1][self.node].points[0]
            word = self.START + self.node*self.RADIX + 2*max(0, min(31, point+16)) + self.goal
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        if self.age >= self.open and not self.done and action in CHOICES:
            model = sowing_trees()[1]
            self.node = model[self.node].branches[regime == 'dynamics' and active][CHOICES.index(action)]
            self.done = not model[self.node].branches
        self.fault(action)

    def quality(self, regime, active):
        if not self.done:
            return 0.
        goal = self.goal ^ int(regime == 'objective' and active)
        low, high = sowing_range(self.root, regime == 'dynamics' and active, goal)
        score = sowing_trees()[1][self.node].points[goal]
        return self.grade * max(0., min(1., (score-low)/(high-low)))

    @classmethod
    def expert(cls, word, _memory, law):
        if word < cls.START:
            return KEEP
        index, extra = divmod(word-cls.START, cls.RADIX)
        goal, revised = (extra & 1) ^ int(law == 'objective'), law == 'dynamics'
        branches = sowing_trees()[1][index].branches[revised]
        return CHOICES[max(range(3), key=lambda option: sowing_range(branches[option], revised, goal)[1])]


def friction_step(position, speed, contact, command, revised, disturbance=0.):
    force = .28 * (int(command == SECURE) - int(command == REVERSE))
    slip_limit, sliding = (.17, .10) if revised else (.11, .07)
    forcing = force - .035*contact + disturbance
    if command == FAST:
        next_speed = .10 * speed + disturbance
    elif abs(speed) < .037 and abs(forcing) <= slip_limit:
        next_speed = 0.
    else:
        next_speed = .63*speed + forcing - copysign(sliding, speed if abs(speed) >= .037 else forcing)
    next_position = min(1.55, max(-1.55, position + next_speed))
    next_contact = .82*contact + .18*copysign(1., next_speed) if next_speed else .78*contact
    return next_position, next_speed if abs(next_position) < 1.55 else 0., next_contact


class StickSlipPositioning(DelayedChallenge):
    """A carriage under stochastic local friction changes and irregular target commands."""

    horizon, baseline, ceiling = 115, .229, .979
    rates, scale, offset, modulus = (.99951, .00017, .00021, .00011), 11, 134, 999983
    SIDE, RADIX, RESOLUTION, LIMIT = .72, 128, 24, 1.6
    repeated, redirect = SECURE, REVERSE

    def initialize(self):
        self.position, self.speed, self.contact = self.rng.uniform(-.17, .17), 0., self.rng.uniform(-.3, .3)
        self.first = self.rng.getrandbits(1)
        self.switches = (self.rng.randrange(24, 45), self.rng.randrange(64, 77))
        self.disturbance = tuple(self.rng.uniform(-.012, .012) for _ in range(self.horizon))
        self.powered, self.grade = False, self.rng.uniform(.99, 1.)

    def target(self):
        return self.first ^ (sum(self.age >= age for age in self.switches) & 1)

    def observe(self, regime, active):
        position = round((self.position + self.LIMIT) * self.RESOLUTION)
        speed = round((self.speed + self.LIMIT) * self.RESOLUTION)
        word = 2*(position*self.RADIX + speed) + self.target()
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        self.position, self.speed, self.contact = friction_step(self.position, self.speed, self.contact, command,
                                                               regime == 'dynamics' and active,
                                                               self.disturbance[self.age])
        self.powered |= command != KEEP
        self.fault(command)

    def quality(self, regime, active):
        side = self.target() ^ int(regime == 'objective' and active)
        gap = abs(self.position - self.SIDE*(2*side-1))
        loss = 1.8*max(0., gap-.15) + .55*max(0., abs(self.speed)-.09)
        return self.grade*max(0., 1.-loss) if self.powered else 0.

    @classmethod
    def expert(cls, word, _memory, law):
        reading, side = divmod(word, 2)
        side ^= int(law == 'objective')
        position, speed = (value/cls.RESOLUTION-cls.LIMIT for value in divmod(reading, cls.RADIX))
        target, revised = cls.SIDE*(2*side-1), law == 'dynamics'

        def loss(command):
            next_x, next_v, _ = friction_step(position, speed, 0., command, revised)
            return abs(next_x+.25*next_v-target) + .11*abs(next_v)

        return min(CHOICES, key=loss)


class AcousticLocalization(DelayedChallenge):
    """Accumulate censored stochastic bearings before a single irreversible decision."""

    horizon, baseline, ceiling = 123, .234, .984
    rates, scale, offset, modulus = (.99952, .00020, .00017, .00011), 29, 43, 257
    WAIT, BEARING, READY, CLOSED = 1, 11, 31, 35
    repeated, redirect = FAST, REVERSE

    def initialize(self):
        self.source, self.ready = self.rng.randrange(3), self.rng.randrange(51, 88)
        self.events = tuple(self.rng.random() < .66 for _ in range(self.horizon))
        self.noise = tuple(self.rng.choices((0, 1, 2), weights=(.82, .09, .09), k=self.horizon))
        self.report, self.choice, self.grade = self.WAIT, None, self.rng.uniform(.99, 1.)

    def observe(self, regime, active):
        if self.choice is not None:
            word = self.CLOSED
        elif self.age >= self.ready:
            word = self.READY
        else:
            word = self.report
            if regime == 'observation' and active and self.BEARING <= word < self.BEARING+6:
                word = self.BEARING + (word-self.BEARING) % 3
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        self.report = self.WAIT
        if self.choice is None and self.age >= self.ready and command in CHOICES:
            self.choice = CHOICES.index(command)
        elif self.age < self.ready and command in (FAST, SECURE) and self.events[self.age]:
            view = int(command == SECURE)
            bearing = (self.source + view + self.noise[self.age] + int(regime == 'dynamics' and active)) % 3
            self.report = self.BEARING + 3*view + bearing
        self.fault(command)

    def quality(self, regime, active):
        correct = (self.source + int(regime == 'objective' and active)) % 3
        return self.grade * (self.choice == correct)

    @classmethod
    def remember(cls, word, counts, last, law):
        if counts is None:
            counts = (0, 0, 0)
        if cls.BEARING <= word < cls.BEARING+6:
            view, bearing = divmod(word-cls.BEARING, 3)
            if law == 'observation':
                view = int(last == SECURE)
            index = (bearing-view-int(law == 'dynamics')) % 3
            counts = tuple(value + (item == index) for item, value in enumerate(counts))
        return counts

    @classmethod
    def expert(cls, word, counts, law):
        if word == cls.CLOSED:
            return KEEP
        if word != cls.READY:
            return SECURE
        return CHOICES[(counts.index(max(counts)) + int(law == 'objective')) % 3]


PERMUTATIONS = tuple(permutations(range(4)))
PRODUCT = tuple(tuple(PERMUTATIONS.index(tuple(right[index] for index in left)) for right in PERMUTATIONS)
                for left in PERMUTATIONS)
STAGES = 5


@cache
def assembly_templates():
    random = Random('permutation-assembly-after-public-history-seal')
    return tuple((tuple(tuple(random.sample(range(len(PERMUTATIONS)),3)) for _ in range(STAGES)),
                  random.randrange(len(PERMUTATIONS))) for _ in range(60))


def placement(state, instruction, revised, step):
    product = PRODUCT[state][instruction]
    return PRODUCT[product][7] if revised and step % 2 == 0 else product


@cache
def optimum(offers, cursor, state, target, revised):
    if cursor == STAGES:
        return sum(left == right for left, right in zip(PERMUTATIONS[state], PERMUTATIONS[target], strict=True)), None
    values = [optimum(offers, cursor+1, placement(state, command, revised, cursor), target, revised)[0]
              for command in offers[cursor]]
    index = max(range(3), key=values.__getitem__)
    return values[index], index


class PermutationAssembly(DelayedChallenge):
    """Compose irreversible permutations of connector labels after asynchronous previews."""

    horizon, baseline, ceiling = 124, .227, .977
    rates, scale, offset, modulus = (.99950, .00018, .00020, .00012), 41, 109, 65521
    GOAL, OFFER, READY, WAIT = 1000, 100, 20, 1
    repeated, redirect = REVERSE, FAST

    def initialize(self):
        self.offers, self.target = self.rng.choice(assembly_templates())
        self.ready = 57
        self.times = dict(zip(self.rng.sample(range(1, 50), 3*STAGES), range(3*STAGES), strict=True))
        self.cursor, self.state, self.grade = 0, 0, self.rng.uniform(.989, 1.)

    def observe(self, regime, active):
        if self.age == 0:
            word = self.GOAL + self.target
        elif self.age in self.times:
            slot = self.times[self.age]
            word = self.OFFER + 24*slot + self.offers[slot//3][slot%3]
        elif self.age >= self.ready:
            word = self.READY + self.cursor
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        if self.age >= self.ready and self.cursor < STAGES and action in CHOICES:
            command = self.offers[self.cursor][CHOICES.index(action)]
            self.state = placement(self.state, command, regime == 'dynamics' and active, self.cursor)
            self.cursor += 1
        self.fault(action)

    def quality(self, regime, active):
        if self.cursor != STAGES:
            return 0.
        revised = regime == 'dynamics' and active
        target = PRODUCT[self.target][9] if regime == 'objective' and active else self.target
        best, _ = optimum(self.offers, 0, 0, target, revised)
        matches, _ = optimum(self.offers, STAGES, self.state, target, revised)
        return self.grade * float(matches >= best and best > 0)

    @classmethod
    def remember(cls, word, prior, action, law):
        if prior is None:
            return word-cls.GOAL, (), 0, 0
        target, seen, state, count = prior
        if cls.OFFER <= word < cls.GOAL:
            seen = tuple(sorted((*seen, divmod(word-cls.OFFER, 24))))
        elif cls.READY+count+1 == word and action in CHOICES and len(seen) == 3*STAGES:
            state = placement(state, seen[3*count+CHOICES.index(action)][1], law == 'dynamics', count)
            count += 1
        return target, seen, state, count

    @classmethod
    def expert(cls, word, memory, law):
        target, seen, state, count = memory
        if not cls.READY <= word < cls.READY+STAGES or len(seen) != 3*STAGES:
            return KEEP
        offers = tuple(tuple(value for _, value in seen[start:start+3]) for start in range(0, 3*STAGES, 3))
        target = PRODUCT[target][9] if law == 'objective' else target
        return CHOICES[optimum(offers, count, state, target, law == 'dynamics')[1]]


TASKS = {NATIVE: MancalaSowing, CONTACT: StickSlipPositioning, FILTER: AcousticLocalization,
         ASSEMBLY: PermutationAssembly, REFUSAL: AcousticLocalization}


def validate_mechanisms():
    if len(sowing_trees()[0]) != 36 or len(assembly_templates()) != 60:
        raise ValueError('provide the complete native roots and independent assembly templates')
    if any(optimum(offers, 0, 0, PRODUCT[target][offset], revised)[0] <= 0 for offers, target in assembly_templates()
           for offset, revised in product((0, 9), (False, True))):
        raise ValueError('every public assembly goal needs reachable positive quality')

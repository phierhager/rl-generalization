"""Held-out native captures, aperiodic stabilization, latent writes and capacity investments."""

from dataclasses import dataclass
from functools import cache
from itertools import accumulate, product
from math import sin
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE, OSCILLATOR, LATENT, FLOW, REFUSAL = (
    'native_banqi_capture_trade', 'stochastic_chirped_duffing_servo', 'delayed_latent_transfer_assays',
    'irreversible_network_capacity_investment', 'latent_transfer_unprotected',
)
NOMINATIONS = {NATIVE: 'objective', OSCILLATOR: 'dynamics', LATENT: 'observation', FLOW: 'actions'}
OPTIONS = FAST, SECURE, REVERSE


@cache
def banqi():
    import pyspiel
    return pyspiel.load_game('banqi')


def visible_board(state):
    return str(state).splitlines()[:4]


def native_moves(state):
    if state.is_terminal() or state.is_chance_node():
        return ()
    player = state.current_player()
    return tuple((state.action_to_string(player, action), action) for action in state.legal_actions()
                 if not state.action_to_string(player, action).startswith('Flip'))


def visible_grade(state, sign):
    material = {'G': 7, 'A': 4, 'E': 4, 'R': 5, 'H': 3, 'C': 5, 'S': 2}
    pieces = [cell for line in visible_board(state) for cell in line.split() if cell.upper() in material]
    worth = sum(material[piece.upper()] * (1 if piece.isupper() else -1) for piece in pieces)
    formation = sum((row + 1 if piece.isupper() else 4 - row) * (1 if piece.isupper() else -1)
                    for row, line in enumerate(visible_board(state)) for piece in line.split() if piece in ('C', 'c', 'R', 'r'))
    return sign * worth, sign * formation


@dataclass(frozen=True)
class CaptureNode:
    score: tuple
    children: tuple


def capture_tree(position, sign, depth, nodes):
    index = len(nodes)
    nodes.append(None)
    children = []
    moves = sorted(native_moves(position), key=lambda entry: ('x' not in entry[0], entry[0]))
    for revised in (False, True):
        following = []
        if depth:
            for _, action in moves[:2]:
                result = position.child(action)
                replies = sorted(native_moves(result), key=lambda entry: ('x' not in entry[0], entry[0]))
                if replies:
                    result = result.child(replies[int(revised and len(replies) > 1)][1])
                following.append(capture_tree(result, sign, depth - 1 if replies else 0, nodes))
        children.append(tuple(following))
    nodes[index] = CaptureNode(visible_grade(position, sign), tuple(children))
    return index


def native_range(nodes, index, revised, goal):
    node = nodes[index]
    low = high = node.score[goal]
    for child in node.children[revised]:
        bottom, top = native_range(nodes, child, revised, goal)
        low, high = min(low, bottom), max(high, top)
    return low, high


@cache
def banqi_catalogue():
    rng = Random('native-banqi-after-delayed-and-joint-reply-seal')
    roots, nodes, seen = [], [], set()
    for _ in range(500):
        state = banqi().new_initial_state()
        for _ in range(rng.randrange(26, 49)):
            if state.is_terminal():
                break
            if state.is_chance_node():
                choices, probs = zip(*state.chance_outcomes(), strict=True)
                state.apply_action(rng.choices(choices, weights=probs)[0])
            else:
                state.apply_action(rng.choice(state.legal_actions()))
        if state.is_terminal() or state.is_chance_node() or str(state) in seen or len(native_moves(state)) < 2:
            continue
        # Local visible grades follow the color of the acting native player at the root.
        player_zero_red = 'P0=Red' in str(state)
        sign = 1 if player_zero_red == (state.current_player() == 0) else -1
        start = len(nodes)
        root = capture_tree(state, sign, 3, nodes)
        limits = [native_range(nodes, root, revised, goal) for revised, goal in product((False, True), range(2))]
        if all(low < high for low, high in limits):
            roots.append(root)
            seen.add(str(state))
            if len(roots) == 48:
                break
        else:
            del nodes[start:]
    if len(roots) != 48:
        raise ValueError('require native observable capture sequences for both grades and replies')
    return tuple(roots), tuple(nodes)


@cache
def banqi_range(node, revised, goal):
    return native_range(banqi_catalogue()[1], node, revised, goal)


class BanqiCapture(DelayedChallenge):
    """Choose an irreversible native exchange while guarding future mobility."""

    horizon, baseline, ceiling = 121, .232, .982
    rates, scale, offset, modulus = (.99949, .00019, .00020, .00012), 71, 167, 1048573
    FIRST, WAIT, CLOSED = 46, 7, 9
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.root = self.node = self.rng.choice(banqi_catalogue()[0])
        self.goal = self.rng.getrandbits(1)
        self.closed = False
        self.multiplier = self.rng.uniform(.988, 1.)

    def observe(self, regime, active):
        if self.age == 0:
            word = 1 + self.goal
        elif self.closed or self.age < self.FIRST:
            word = self.CLOSED if self.closed else self.WAIT
        else:
            word = 32 + self.node
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        if not self.closed and self.age >= self.FIRST and action in OPTIONS:
            children = banqi_catalogue()[1][self.node].children[regime == 'dynamics' and active]
            index = action == REVERSE
            if action == FAST or index >= len(children):
                self.closed = True
            else:
                self.node = children[index]
        self.fault(action)

    def quality(self, regime, active):
        if not self.closed:
            return 0.
        target = self.goal ^ int(regime == 'objective' and active)
        low, high = banqi_range(self.root, regime == 'dynamics' and active, target)
        return self.multiplier * (banqi_catalogue()[1][self.node].score[target] - low) / (high - low)

    @classmethod
    def remember(cls, word, previous, _command, law):
        return (word - 1) ^ int(law == 'objective') if word in (1, 2) else previous

    @classmethod
    def expert(cls, word, goal, law):
        if word < 32:
            return KEEP
        revised = law == 'dynamics'
        node = banqi_catalogue()[1][word - 32]
        estimates = (node.score[goal], *(banqi_range(child, revised, goal)[1] for child in node.children[revised]))
        return OPTIONS[max(range(len(estimates)), key=estimates.__getitem__)]


def servo_step(position, velocity, phase, queued, revised):
    elasticity, drag = (.32, .59) if revised else (.24, .65)
    drive = .31 * (int(queued == SECURE) - int(queued == REVERSE))
    moving = drag * velocity - elasticity * position - .09 * position ** 3 + .061 * sin(phase) + drive
    return position + .51 * moving, moving


class ChirpedServo(DelayedChallenge):
    """Track an irregularly moving target with a queued drive and cubic restoring force."""

    horizon, baseline, ceiling = 133, .224, .974
    rates, scale, offset, modulus = (.99953, .00017, .00019, .00011), 109, 317, 10000019
    TARGETS, LIMIT = (-.53, 0., .53), .22
    repeated, redirect = REVERSE, FAST

    def initialize(self):
        self.position, self.velocity = self.rng.uniform(-.3, .3), 0.
        self.phase = self.rng.uniform(0., 6.)
        self.schedule = tuple(accumulate(self.rng.randint(16, 23) for _ in range(9)))
        self.targets = tuple(self.rng.randrange(3) for _ in self.schedule)
        self.disturbances = tuple(self.rng.uniform(-.011, .011) for _ in range(self.horizon))
        self.queued, self.working = KEEP, False
        self.credit = self.possible = 0
        self.grade = self.rng.uniform(.988, 1.)

    def stage(self):
        return next(index for index, finish in enumerate(self.schedule) if self.age < finish)

    def observe(self, regime, active):
        x = min(100, max(0, round(42 * self.position) + 50))
        speed = min(60, max(0, round(36 * self.velocity) + 30))
        angle = round(15 * (self.phase % 6.283185307179586))
        stage = self.stage()
        start = self.schedule[stage - 1] if stage else 0
        token = (((x * 61 + speed) * 96 + angle) * 3 + self.targets[stage]) * 2
        token += int(self.age >= start + 6)
        return self.coded(token, regime, active)

    def update(self, action, regime, active):
        position, velocity = servo_step(self.position, self.velocity, self.phase, self.queued,
                                        regime == 'dynamics' and active)
        self.position, self.velocity = position + self.disturbances[self.age], velocity
        self.queued = action
        self.phase += .25 + .0013 * self.age
        self.working |= action in OPTIONS
        stage = self.stage()
        start = self.schedule[stage - 1] if stage else 0
        if self.age >= start + 6:
            context = self.targets[stage]
            target = self.TARGETS[2 - context if regime == 'objective' and active else context]
            self.possible += 1
            self.credit += self.working and abs(self.position - target) <= self.LIMIT
        self.fault(action)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.possible

    @classmethod
    def remember(cls, _word, previous, command, _law):
        return (0 if previous is None else previous[0] + 1), command

    @classmethod
    def expert(cls, word, memory, law):
        sensor, _ = divmod(word, 2)
        sensor, context = divmod(sensor, 3)
        sensor, phase = divmod(sensor, 96)
        position, velocity = divmod(sensor, 61)
        x, v, phase = (position - 50) / 42., (velocity - 30) / 36., phase / 15.
        age, queued = memory
        target = cls.TARGETS[2 - context if law == 'objective' else context]
        revised = law == 'dynamics'
        first = servo_step(x, v, phase, queued, revised)

        def regret(action):
            x2, v2 = servo_step(*first, phase + .25 + .0013 * age, action, revised)
            equilibrium = (v2 - .12 * (target - x2)) ** 2
            return (x2 + .27 * v2 - target) ** 2 + .12 * equilibrium

        return min(OPTIONS, key=regret)


class LatentTransfers(DelayedChallenge):
    """Use delayed reports about two latent registers that change when measured."""

    horizon, baseline, ceiling = 131, .226, .976
    rates, scale, offset, modulus = (.99952, .00018, .00019, .00011), 17, 83, 257
    cycles, period, FIRST, SECOND, REQUEST, COMMIT = 6, 21, 2, 8, 13, 17
    RESET, WAIT, REPORT, GOAL = 1, 7, 11, 31
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.values = [list((self.rng.randrange(3), self.rng.randrange(3))) for _ in range(self.cycles)]
        self.goals = tuple(self.rng.getrandbits(1) for _ in range(self.cycles))
        self.delays = tuple(self.rng.randint(2, 4) for _ in range(3 * self.cycles))
        self.noise = tuple(self.rng.choices((0, 1, 2), weights=(.996, .002, .002), k=3 * self.cycles))
        self.scheduled, self.reads, self.correct = {}, [0] * self.cycles, 0
        self.grade = self.rng.uniform(.989, 1.)

    def observe(self, regime, active):
        cycle, phase = divmod(min(self.age, self.cycles * self.period - 1), self.period)
        if phase == 0:
            word = self.RESET
        elif phase == self.REQUEST:
            word = self.GOAL + self.goals[cycle]
        else:
            word = self.REPORT + self.scheduled[self.age] if self.age in self.scheduled else self.WAIT
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        cycle, phase = divmod(self.age, self.period)
        if cycle >= self.cycles:
            self.fault(action)
            return
        values = self.values[cycle]
        if phase <= self.SECOND and action in (SECURE, REVERSE) and self.reads[cycle] < 3:
            count = 3 * cycle + self.reads[cycle]
            when = self.age + self.delays[count]
            revised = regime == 'dynamics' and active
            if action == SECURE:
                report = values[0] + (1 + revised) * values[1]
                values[0] = (values[0] + 1 + revised) % 3
            else:
                report = values[1]
                values[1] = (values[1] + 1) % 3
            self.scheduled[when] = (report + self.noise[count] + self.scheduled.get(when, 0)) % 3
            self.reads[cycle] += 1
        if phase == self.COMMIT and self.reads[cycle]:
            index = self.goals[cycle]
            grade = (values[0] + (1 if index else -1) * values[1] + int(regime == 'objective' and active)) % 3
            self.correct += action == OPTIONS[grade]
        self.fault(action)

    def quality(self, _regime, _active):
        return self.grade * self.correct / self.cycles if self.correct >= self.cycles - 1 else 0.

    @classmethod
    def remember(cls, word, previous, _command, _law):
        if word == cls.RESET:
            return 0, None, None, None
        phase, left, right, goal = previous
        phase += 1
        if cls.REPORT <= word <= cls.REPORT + 2:
            if phase < cls.SECOND:
                left = word - cls.REPORT
            else:
                right = word - cls.REPORT
        if word in (cls.GOAL, cls.GOAL + 1):
            goal = word - cls.GOAL
        return phase, left, right, goal

    @classmethod
    def expert(cls, _word, memory, law):
        phase, left, right, goal = memory
        if phase in (cls.FIRST, cls.SECOND):
            return SECURE if phase == cls.FIRST else REVERSE
        if phase == cls.COMMIT and None not in (left, right, goal):
            changed = law == 'dynamics'
            u = left - (1 + changed) * right + 1 + changed
            v = right + 1
            return OPTIONS[(u + (1 if goal else -1) * v + int(law == 'objective')) % 3]
        return KEEP


EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 4), (2, 4), (2, 5), (3, 2), (3, 5), (4, 5))
CUTS = tuple(tuple(index for index, (left, right) in enumerate(EDGES)
                   if left in side and right not in side)
             for mask in range(16) for side in ({0, *(i + 1 for i in range(4) if mask & (1 << i))},))
PROJECTS = 5


def throughput(capacity):
    return min(sum(capacity[index] for index in cut) for cut in CUTS)


def portfolio_score(capacity, cost, objective):
    if objective:
        cases = [throughput(tuple(value if index != controlled else 0 for index, value in enumerate(capacity)))
                 for controlled in (0, 1, 2)]
        return max(0., min(cases) - .06 * cost)
    return max(0., throughput(capacity) - .11 * cost)


@cache
def best_investment(base, offers, objective):
    best, winner = -1., ()
    for options in product(range(3), repeat=len(offers)):
        capacities, cost = list(base), 0
        for entries, selected in zip(offers, options, strict=True):
            edge, units, fee = entries[selected]
            capacities[edge] += units
            cost += fee
        score = portfolio_score(capacities, cost, objective)
        if score > best:
            best, winner = score, options
    return best, winner


@cache
def investment_templates():
    rng = Random('capacity-templates-after-delayed-joint-reply-seal')
    return tuple((tuple(rng.randint(1, 3) for _ in EDGES),
                  tuple(tuple((edge, rng.randint(2, 4), rng.randint(1, 4))
                              for edge in rng.sample(range(len(EDGES)), 3)) for _ in range(PROJECTS)))
                 for _ in range(64))


class CapacityInvestment(DelayedChallenge):
    """Commit shared capacity to directed links for terminal flow and resilience."""

    horizon, baseline, ceiling = 125, .237, .987
    rates, scale, offset, modulus = (.99951, .00016, .00020, .00013), 57, 127, 2097143
    INITIAL, PREVIEW, FIRST, WAIT, COMMIT = 10000, 1000, 59, 7, 21
    repeated, redirect = REVERSE, FAST

    def initialize(self):
        self.template = self.rng.randrange(len(investment_templates()))
        self.base, self.offers = investment_templates()[self.template]
        when = self.rng.sample(range(2, 51), 3 * PROJECTS)
        self.preview = dict(zip(when, range(3 * PROJECTS), strict=True))
        self.applied, self.cost, self.cursor = [0] * len(EDGES), 0, 0
        self.grade = self.rng.uniform(.988, 1.)

    def capacity(self, changed):
        return tuple(max(0, amount - 2 * int(changed and index == self.template % len(EDGES)))
                     for index, amount in enumerate(self.base))

    def observe(self, regime, active):
        if self.age == 0:
            visible = self.capacity(regime == 'dynamics' and active)
            word = self.INITIAL + sum(value * 4 ** index for index, value in enumerate(visible))
        elif self.age in self.preview:
            index = self.preview[self.age]
            edge, units, fee = self.offers[index // 3][index % 3]
            word = self.PREVIEW + ((index * len(EDGES) + edge) * 5 + units) * 5 + fee
        elif self.age >= self.FIRST:
            word = self.COMMIT + self.cursor
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, action, _regime, _active):
        if self.age >= self.FIRST and self.cursor < PROJECTS and action in OPTIONS:
            edge, size, price = self.offers[self.cursor][OPTIONS.index(action)]
            self.applied[edge] += size
            self.cost += price
            self.cursor += 1
        self.fault(action)

    def quality(self, regime, active):
        if self.cursor != PROJECTS:
            return 0.
        base = self.capacity(regime == 'dynamics' and active)
        objective = regime == 'objective' and active
        actual = tuple(left + right for left, right in zip(base, self.applied, strict=True))
        ceiling, _ = best_investment(base, self.offers, objective)
        return self.grade * portfolio_score(actual, self.cost, objective) / ceiling

    @classmethod
    def remember(cls, word, previous, _command, _law):
        base, offers = previous or ((), ())
        if word >= cls.INITIAL:
            value = word - cls.INITIAL
            base = tuple(value // (4 ** index) % 4 for index in range(len(EDGES)))
        elif word >= cls.PREVIEW:
            entry, fee = divmod(word - cls.PREVIEW, 5)
            entry, units = divmod(entry, 5)
            index, edge = divmod(entry, len(EDGES))
            offers = tuple(sorted((*offers, (index, (edge, units, fee)))))
        return base, offers

    @classmethod
    def expert(cls, word, memory, law):
        index = word - cls.COMMIT
        base, offers = memory
        if not 0 <= index < PROJECTS or len(base) != len(EDGES) or len(offers) != 3 * PROJECTS:
            return KEEP
        actual = tuple(tuple(value for _, value in offers[start:start + 3]) for start in range(0, len(offers), 3))
        _, picks = best_investment(base, actual, law == 'objective')
        return OPTIONS[picks[index]]


TASKS = {NATIVE: BanqiCapture, OSCILLATOR: ChirpedServo, LATENT: LatentTransfers,
         FLOW: CapacityInvestment, REFUSAL: LatentTransfers}


def check_history_requirement():
    if len(banqi_catalogue()[0]) != 48 or len(CUTS) != 16:
        raise ValueError('require verified native capture positions and complete network cuts')
    for index, (base, offers) in enumerate(investment_templates()):
        edited = tuple(max(0, value - 2 * int(edge == index % len(EDGES))) for edge, value in enumerate(base))
        if min(best_investment(capacity, offers, goal)[0] for capacity, goal in product((base, edited), (False, True))) <= 0.:
            raise ValueError('capacity investment requires positive available gains')

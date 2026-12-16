"""External cannon tactics, resistive memory, sensor recovery, and stable allocation."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import permutations, product
from random import Random
from re import findall

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


XIANGQI = 'native_xiangqi_cannon_screen'
BRIDGE = 'memristive_bridge_hysteresis'
RECEIVER = 'fatigue_limited_regenerative_sensor'
MATCHING = 'streamed_irreversible_stable_matching'
REFUSAL = 'matching_without_protected_retreat'
NOMINATIONS = {XIANGQI: 'objective', BRIDGE: 'dynamics', RECEIVER: 'observation', MATCHING: 'actions'}
CHOICES = FAST, SECURE, REVERSE
VALUES = {'r': 9, 'h': 4, 'c': 5, 'e': 2, 'a': 2, 's': 1, 'g': 0, '.': 0}


@cache
def native_game():
    import pyspiel

    return pyspiel.load_game('xiangqi')


def cannon_moves(state):
    board = str(state).splitlines()[:10]
    moves = []
    for action in state.legal_actions():
        name = state.action_to_string(state.current_player(), action)
        _, _, row, column = map(int, findall(r'\d+', name))
        destination = board[row][column].lower()
        moves.append((name[0].lower() != 'c', -VALUES[destination], action))
    return sorted(moves)


def board_grade(state, player):
    board = str(state).splitlines()[:10]
    material = sum(VALUES[piece.lower()] * (1 if piece.isupper() else -1) for line in board for piece in line)
    reach = sum(((9-row) if piece == 'C' else -row) for row, line in enumerate(board) for piece in line if piece in 'Cc')
    sign = 1 if player == 0 else -1
    return sign * material, sign * reach


@dataclass(frozen=True)
class CannonNode:
    value: tuple
    next_states: tuple


@cache
def cannon_catalogue():
    stream = Random('coherent-event-external-xiangqi-roots')
    roots, tree, memo = [], [], {}

    def node(state, player, depth):
        key = (state.serialize(), player, depth)
        if key in memo:
            return memo[key]
        index = len(tree)
        memo[key] = index
        tree.append(None)
        moves = [] if depth == 0 or state.is_terminal() else cannon_moves(state)[:len(CHOICES)]
        successors = []
        for revised in (False, True):
            children = []
            for _, _, action in moves:
                next_state = state.child(action)
                if not next_state.is_terminal():
                    reply = cannon_moves(next_state)
                    next_state.apply_action(reply[int(revised and len(reply) > 1)][2])
                children.append(node(next_state, player, depth - 1))
            successors.append(tuple(children))
        tree[index] = CannonNode(board_grade(state, player), tuple(successors))
        return index

    @cache
    def limits(index, revised, goal):
        parent = tree[index]
        children = parent.next_states[revised]
        if not children:
            return (parent.value[goal],) * 2
        bounds = [limits(child, revised, goal) for child in children]
        return min(floor for floor, _ in bounds), max(ceiling for _, ceiling in bounds)

    for _ in range(360):
        state = native_game().new_initial_state()
        for _ in range(stream.randint(12, 42)):
            if not state.is_terminal():
                state.apply_action(stream.choice(state.legal_actions()))
        if state.is_terminal() or not any(not other and capture < 0 for other, capture, _ in cannon_moves(state)):
            continue
        start = node(state, state.current_player(), 3)
        ranges = [limits(start, revised, goal) for revised, goal in product((False, True), range(2))]
        if start not in roots and all(low < high for low, high in ranges):
            roots.append(start)
            if len(roots) == 36:
                break
    if len(roots) != 36:
        raise ValueError('include distinct native cannon captures with both objectives attainable')
    return tuple(roots), tuple(tree), limits


class CannonScreen(DelayedChallenge):
    """A captured piece must be reachable through exactly one native cannon screen."""

    horizon, baseline, ceiling = 117, .218, .968
    rates, scale, offset, modulus = (.99946, .00021, .00020, .00013), 173, 331, 2147483647

    def initialize(self):
        self.opens = self.rng.randint(18, 46)
        roots, self.nodes, self.limits = cannon_catalogue()
        self.root = self.position = self.rng.choice(roots)

    def observe(self, regime, active):
        return self.coded(1 if self.age < self.opens else 100 + self.position, regime, active)

    def update(self, command, regime, active):
        branches = self.nodes[self.position].next_states[active and regime == 'dynamics']
        if self.age >= self.opens and branches and command in CHOICES:
            self.position = branches[min(CHOICES.index(command), len(branches) - 1)]
        self.fault(command)

    def quality(self, regime, active):
        revised, goal = active and regime == 'dynamics', active and regime == 'objective'
        if self.nodes[self.position].next_states[revised]:
            return 0.
        low, high = self.limits(self.root, revised, goal)
        return min(1., max(0., (self.nodes[self.position].value[goal] - low) / (high - low)))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < 100:
            return KEEP
        _, nodes, limits = cannon_catalogue()
        choices = nodes[reading - 100].next_states[law == 'dynamics']
        if not choices:
            return KEEP
        best = max(range(len(choices)), key=lambda index: limits(choices[index], law == 'dynamics', law == 'objective')[1])
        return CHOICES[best]


def bridge_step(left, right, command, revised):
    first, second = {KEEP: (0., 0.), FAST: (.09, .08), SECURE: (.23, -.16), REVERSE: (-.16, .23)}[command]
    coherence = .037 if revised else .021
    transfer = coherence * (left - right) * (1 + (left - right)**2)
    weight = .77 if revised else 1.
    update = (left + weight*first*(.45 + left*(1-left)) - .025*left - transfer,
              right + weight*second*(.45 + right*(1-right)) - .025*right + transfer)
    return tuple(min(1., max(0., value)) for value in update)


def bridge_error(left, right, reverse):
    goal = (.27, .77) if reverse else (.77, .27)
    return (left-goal[0])**2 + (right-goal[1])**2


class MemristiveBridge(DelayedChallenge):
    """Program two interacting persistent conductances from quantized currents."""

    horizon, prepare, baseline, ceiling = 103, 29, .224, .974
    rates, scale, offset, modulus = (.99945, .00021, .00023, .00011), 31, 53, 4093
    BINS = 41

    def initialize(self):
        self.left = self.rng.uniform(.05, .47)
        self.right = self.rng.uniform(.08, .46)
        self.noise = [(self.rng.uniform(-.008, .008), self.rng.uniform(-.008, .008)) for _ in range(self.horizon)]
        self.loss, self.powered = [0., 0.], False

    def observe(self, regime, active):
        left, right = (round(value * (self.BINS-1)) for value in (self.left, self.right))
        return self.coded(left * self.BINS + right, regime, active)

    def update(self, command, regime, active):
        values = bridge_step(self.left, self.right, command, active and regime == 'dynamics')
        self.left, self.right = (min(1., max(0., value+error)) for value, error in zip(values, self.noise[self.age]))
        self.powered |= command != KEEP
        if self.age >= self.prepare:
            for goal in range(2):
                self.loss[goal] += bridge_error(self.left, self.right, goal)
        self.fault(command)

    def quality(self, regime, active):
        current = self.loss[active and regime == 'objective']
        return max(0., 1. - 2.0 * current / (self.horizon - 1 - self.prepare)) if self.powered else 0.

    @classmethod
    def expert(cls, reading, _history, law):
        left, right = (value / (cls.BINS-1) for value in divmod(reading, cls.BINS))
        return min(cls.actions, key=lambda command: bridge_error(
            *bridge_step(left, right, command, law == 'dynamics'), law == 'objective'))


class RegenerativeReceiver(DelayedChallenge):
    """Actively sense a sequence of latent classes with command-induced fatigue."""

    horizon, baseline, ceiling = 129, .216, .966
    rates, scale, offset, modulus = (.99946, .00020, .00021, .00013), 47, 23, 401
    START, WORK, REQUEST = 1, 2, 29
    rounds = 6

    def initialize(self):
        self.starts = [self.rng.randrange(7, 12)]
        for _ in range(self.rounds - 1):
            self.starts.append(self.starts[-1] + self.rng.randint(17, 20))
        self.requests = [start+self.rng.randint(12, 15) for start in self.starts]
        self.targets = [self.rng.randrange(3) for _ in range(self.rounds)]
        self.perturbations = [self.rng.random() for _ in range(self.horizon)]
        self.channel, self.reply, self.total = 0., 0, 0

    def current(self):
        return next((index for index, (start, stop) in enumerate(zip(self.starts, self.requests))
                     if start <= self.age <= stop), None)

    def observe(self, regime, active):
        batch = self.current()
        reading = 0
        if batch is not None:
            if self.age == self.requests[batch]:
                reading = self.REQUEST
            elif self.age == self.starts[batch]:
                reading = self.START
            else:
                reading = self.reply or self.WORK
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        batch = self.current()
        self.reply = 0
        sensor = SECURE if active and regime == 'dynamics' else FAST
        if batch is not None and self.age == self.requests[batch]:
            target = (self.targets[batch] + (active and regime == 'objective')) % 3
            self.total += command == CHOICES[target]
        elif batch is not None and command == sensor:
            noise = self.perturbations[self.age]
            if self.channel < .64 and noise > .08:
                wrong = int(.08 < noise < .12) + int(.08 < noise < .10)
                self.reply = 4 + (self.targets[batch] + wrong) % 3
            self.channel = min(1., self.channel + .61)
        else:
            self.channel = max(0., self.channel - .52)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.total / self.rounds

    @classmethod
    def remember(cls, reading, prior, _command, _law):
        age, reports = prior or (0, ())
        if reading == cls.START:
            return 0, ()
        return age+1, reports+(reading,) if 4 <= reading <= 6 else reports

    @classmethod
    def expert(cls, reading, history, law):
        age, reports = history
        if reading == cls.REQUEST and reports:
            highest = Counter(reports).most_common(1)[0][0]-4
            return CHOICES[(highest+(law == 'objective')) % 3]
        if reading and reading != cls.REQUEST and age % 2 == 0:
            return SECURE if law == 'dynamics' else FAST
        return KEEP


@cache
def preferences():
    stream = Random('coherent-event-external-stable-matching')
    orders = tuple(permutations(range(3)))
    return tuple(tuple(tuple(stream.choice(orders) for _ in range(3)) for _ in range(2)) for _ in range(72))


def ranks(instance, revised):
    jobs, workers = preferences()[instance]
    return jobs, tuple(row[::-1] for row in workers) if revised else workers


def merit(match, jobs, workers, objective):
    ranks_job = [jobs[job].index(worker) for job, worker in enumerate(match)]
    ranks_worker = [workers[worker].index(job) for job, worker in enumerate(match)]
    if objective:
        return -sum(ranks_job) - sum(ranks_worker)
    blocks = sum(jobs[job].index(worker) < ranks_job[job] and
                 workers[worker].index(job) < ranks_worker[match.index(worker)]
                 for job, worker in product(range(3), repeat=2))
    return -blocks


@cache
def optimal_match(instance, revised, objective):
    jobs, workers = ranks(instance, revised)
    best = max(permutations(range(3)), key=lambda match: merit(match, jobs, workers, objective))
    return best, merit(best, jobs, workers, objective)


class StableMatching(DelayedChallenge):
    """Irreversibly assign workers as jobs arrive, with a terminal stability objective."""

    horizon, baseline, ceiling = 118, .228, .978
    rates, scale, offset, modulus = (.99943, .00023, .00022, .00012), 53, 317, 4093
    rounds, NOTICE = 4, 100

    def initialize(self):
        opening = self.rng.randint(12, 24)
        self.requests, self.deals = [], [self.rng.randrange(len(preferences())) for _ in range(self.rounds)]
        self.assignments = [[-1]*3 for _ in range(self.rounds)]
        for batch in range(self.rounds):
            for role in self.rng.sample(range(3), 3):
                self.requests.append((opening, batch, role))
                opening += self.rng.randint(5, 7)

    def event(self):
        return next(((batch, role) for start, batch, role in self.requests
                     if start <= self.age < start+3 and self.assignments[batch][role] == -1), None)

    def observe(self, regime, active):
        request = self.event()
        word = 0
        if request is not None:
            batch, role = request
            free = sum(1 << worker for worker in range(3) if worker not in self.assignments[batch])
            word = self.NOTICE + 8*(3*self.deals[batch]+role) + free
        return self.coded(word, regime, active)

    def update(self, command, _regime, _active):
        request = self.event()
        if request is not None and command in CHOICES:
            batch, role = request
            worker = CHOICES.index(command)
            self.assignments[batch][role] = worker if worker not in self.assignments[batch] else -2
        self.fault(command)

    def quality(self, regime, active):
        revised, objective = active and regime == 'dynamics', active and regime == 'objective'
        for instance, assignment in zip(self.deals, self.assignments, strict=True):
            if set(assignment) != {0, 1, 2}:
                return 0.
            jobs, workers = ranks(instance, revised)
            if merit(assignment, jobs, workers, objective) != optimal_match(instance, revised, objective)[1]:
                return 0.
        return 1.

    @classmethod
    def expert(cls, reading, _history, law):
        if reading < cls.NOTICE:
            return KEEP
        context, available = divmod(reading - cls.NOTICE, 8)
        deal, role = divmod(context, 3)
        goal = optimal_match(deal, law == 'dynamics', law == 'objective')[0][role]
        return CHOICES[goal] if available & (1 << goal) else KEEP


TASKS = {XIANGQI: CannonScreen, BRIDGE: MemristiveBridge, RECEIVER: RegenerativeReceiver,
         MATCHING: StableMatching, REFUSAL: StableMatching}

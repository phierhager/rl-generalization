"""First assessments selected after sealing randomized motion service."""

from dataclasses import dataclass
from functools import cache
from itertools import product
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE, SHEAR, COMPETING, PACKING, REFUSAL = (
    'native_cursor_go_placement', 'stochastic_nonnormal_shear_buffer', 'censored_competing_event_times',
    'irreversible_masked_strip_packing', 'competing_events_unprotected',
)
NOMINATIONS = {NATIVE: 'objective', SHEAR: 'dynamics', COMPETING: 'observation', PACKING: 'actions'}
OPTIONS = FAST, SECURE, REVERSE


@cache
def go():
    import pyspiel
    return pyspiel.load_game('cursor_go(board_size=5,komi=0.5,max_cursor_moves=16)')


def pressure_board(state):
    board = [line.split()[1] for line in str(state).splitlines() if line.strip() and line.split()[0].isdigit()]
    if len(board) != 5 or any(len(line) != 5 for line in board):
        raise ValueError('the native Cursor Go adapter needs the public 5 by 5 board')
    return ''.join(board)


def liberties(board, piece):
    adjacent = set()
    for index, value in enumerate(board):
        if value != piece:
            continue
        row, col = divmod(index, 5)
        for y, x in ((row + 1, col), (row - 1, col), (row, col + 1), (row, col - 1)):
            if 0 <= y < 5 and 0 <= x < 5 and board[5 * y + x] == '+':
                adjacent.add((y, x))
    return len(adjacent)


def placed(state, player, revised):
    position = state.child(4 if 4 in state.legal_actions() else 5)
    if not position.is_terminal():
        move = 2 if revised else 3
        if move in position.legal_actions():
            position.apply_action(move)
        position.apply_action(4 if 4 in position.legal_actions() else 5)
    board = pressure_board(position)
    own, other = ('X', 'O') if player == 0 else ('O', 'X')
    return board.count(own) - board.count(other), liberties(board, own) - liberties(board, other)


@dataclass(frozen=True)
class Cursor:
    scores: tuple
    moves: tuple


def cursor_tree(position, player, remaining, stage, nodes):
    index = len(nodes)
    nodes.append(None)
    directions = (2, 3) if stage % 2 == 0 else (0, 1)
    moves = ()
    if remaining:
        children = []
        for move in directions:
            following = position.child(move) if move in position.legal_actions() else position
            children.append(cursor_tree(following, player, remaining - 1, stage + 1, nodes))
        moves = tuple(children)
    nodes[index] = Cursor(tuple(placed(position, player, revised) for revised in (False, True)), moves)
    return index


def cursor_bounds(nodes, node, revised, goal):
    entry = nodes[node]
    lowest = highest = entry.scores[revised][goal]
    for child in entry.moves:
        lower, upper = cursor_bounds(nodes, child, revised, goal)
        lowest, highest = min(lowest, lower), max(highest, upper)
    return lowest, highest


@cache
def cursor_catalogue():
    rng = Random('native-cursor-go-after-randomized-motion-seal')
    heads, nodes = [], []
    seen = set()
    for _ in range(450):
        position = go().new_initial_state()
        for _ in range(rng.randint(5, 12)):
            for _ in range(rng.randint(1, 4)):
                directions = [move for move in position.legal_actions() if move < 4]
                if directions:
                    position.apply_action(rng.choice(directions))
            position.apply_action(4 if 4 in position.legal_actions() else 5)
            if position.is_terminal():
                break
        if position.is_terminal() or str(position) in seen:
            continue
        first = len(nodes)
        head = cursor_tree(position, position.current_player(), 4, 0, nodes)
        if all(lower < upper for lower, upper in
               (cursor_bounds(nodes, head, revise, goal) for revise, goal in product((False, True), range(2)))):
            heads.append(head)
            seen.add(str(position))
            if len(heads) == 40:
                break
        else:
            del nodes[first:]
    if len(heads) != 40:
        raise ValueError('require forty playable native boards with score headroom for both objectives and responses')
    return tuple(heads), tuple(nodes)


@cache
def cursor_range(node, revised, goal):
    return cursor_bounds(cursor_catalogue()[1], node, revised, goal)


class CursorPlacement(DelayedChallenge):
    """Plan native cursor moves before a binding placement and native reply."""

    horizon, baseline, ceiling = 119, .229, .979
    rates, scale, offset, modulus = (.99951, .00017, .00021, .00011), 41, 113, 6007
    START, WAIT, CLOSED, PLACE = 1, 7, 9, 53
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.root = self.node = self.rng.choice(cursor_catalogue()[0])
        self.goal = self.rng.getrandbits(1)
        self.placed = False
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        if self.age == 0:
            word = self.START + self.goal
        elif self.placed or self.age < self.PLACE:
            word = self.CLOSED if self.placed else self.WAIT
        else:
            word = 32 + self.node
        return self.coded(word, regime, active)

    def update(self, action, _regime, _active):
        if not self.placed and self.age >= self.PLACE and action in OPTIONS:
            options = cursor_catalogue()[1][self.node].moves
            if action == FAST or not options:
                self.placed = True
            else:
                self.node = options[action == REVERSE]
        self.fault(action)

    def quality(self, regime, active):
        if not self.placed:
            return 0.
        goal = self.goal ^ int(regime == 'objective' and active)
        revised = regime == 'dynamics' and active
        low, high = cursor_range(self.root, revised, goal)
        value = cursor_catalogue()[1][self.node].scores[revised][goal]
        return self.grade * (value - low) / (high - low)

    @classmethod
    def remember(cls, word, previous, _command, law):
        return (word - cls.START) ^ int(law == 'objective') if word in (1, 2) else previous

    @classmethod
    def expert(cls, word, goal, law):
        if word < 32:
            return KEEP
        node = cursor_catalogue()[1][word - 32]
        revised = law == 'dynamics'
        values = (node.scores[revised][goal], *(cursor_range(child, revised, goal)[1] for child in node.moves))
        return OPTIONS[max(range(len(values)), key=values.__getitem__)]


def shear_step(flow, gradient, command, revised, shock=0.):
    coupling, retention = (.39, .62) if revised else (.48, .55)
    drive = int(command == SECURE) - int(command == REVERSE)
    throttle = .42 if command == FAST else retention
    after = .84 * flow + coupling * gradient - .075 * flow * abs(flow) + shock
    return min(.99, max(-.99, after)), throttle * gradient + .23 * drive


class ShearBuffer(DelayedChallenge):
    """Control a downstream flow through delayed nonnormal coupling."""

    period, cycles, first_credit = 22, 6, 10
    horizon, baseline, ceiling = cycles * period + 1, .223, .973
    rates, scale, offset, modulus = (.99951, .00018, .00019, .00012), 53, 131, 104729
    GOALS, BAND = (-.48, 0., .48), .18
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.goals = tuple(self.rng.randrange(3) for _ in range(self.cycles))
        self.shocks = tuple(self.rng.uniform(-.013, .013) for _ in range(self.horizon))
        self.flow = self.rng.uniform(-.12, .12)
        self.gradient = self.score = 0.
        self.engaged = False
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        cycle, phase = divmod(min(self.age, self.horizon - 2), self.period)
        flow = min(80, max(0, round(40. * self.flow) + 40))
        gradient = (8 if regime == 'observation' and active else
                    min(16, max(0, round(13. * self.gradient) + 8)))
        word = ((flow * 17 + gradient) * 3 + self.goals[cycle]) * self.period + phase
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        cycle, phase = divmod(self.age, self.period)
        self.flow, self.gradient = shear_step(self.flow, self.gradient, action,
                                              regime == 'dynamics' and active, self.shocks[self.age])
        self.engaged |= action in OPTIONS
        goal = self.GOALS[2 - self.goals[cycle] if regime == 'objective' and active else self.goals[cycle]]
        self.score += phase >= self.first_credit and self.engaged and abs(self.flow - goal) <= self.BAND
        self.fault(action)

    def quality(self, _regime, _active):
        return self.grade * self.score / (self.cycles * (self.period - self.first_credit))

    @classmethod
    def remember(cls, _word, previous, command, law):
        return shear_step(0., previous if previous is not None else 0., command, law == 'dynamics')[1]

    @classmethod
    def expert(cls, word, gradient, law):
        sensor, goal = divmod(word // cls.period, 3)
        flow, measured = divmod(sensor, 17)
        flow = (flow - 40) / 40.
        drive = gradient if law == 'observation' else (measured - 8) / 13.
        target = cls.GOALS[2-goal if law == 'objective' else goal]
        changed = law == 'dynamics'

        def distance(action):
            state = shear_step(flow, drive, action, changed)
            return abs(shear_step(*state, KEEP, changed)[0] - target)

        return min(OPTIONS, key=distance)


def event_time(classification, cause, revision, jitter):
    return 2 + 3 * classification + int(cause == 1 and revision) + jitter


class CompetingEvents(DelayedChallenge):
    """Isolate the later of two hidden event clocks by suppressing its competitor."""

    period, cycles = 24, 5
    horizon, baseline, ceiling = period * cycles + 1, .236, .986
    rates, scale, offset, modulus = (.99952, .00016, .00021, .00011), 17, 19, 127
    FIRST, SECOND, COMMIT = 2, 11, 22
    START, WAIT, REQUEST, SIGNAL = 1, 7, 11, 31
    repeated, redirect = REVERSE, FAST

    def initialize(self):
        self.latencies = tuple(tuple(self.rng.randrange(2) for _ in range(2)) for _ in range(self.cycles))
        self.requests = tuple(self.rng.randrange(2) for _ in range(self.cycles))
        self.jitter = tuple(tuple(self.rng.randrange(2) for _ in range(2)) for _ in range(self.cycles * 2))
        self.events, self.correct = {}, 0
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        cycle, phase = divmod(min(self.age, self.horizon - 2), self.period)
        if self.age in self.events:
            word = self.SIGNAL + (0 if regime == 'observation' and active else 1 + self.events[self.age])
        elif phase == 0:
            word = self.START
        elif phase == self.COMMIT:
            word = self.REQUEST + self.requests[cycle]
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        cycle, phase = divmod(self.age, self.period)
        values = self.latencies[cycle]
        if phase in (self.FIRST, self.SECOND) and action != KEEP:
            tested = (0, 1) if action == FAST else (int(action == REVERSE),)
            index = 2 * cycle + int(phase == self.SECOND)
            changed = regime == 'dynamics' and active
            duration, cause = min((event_time(values[cause], cause, changed, self.jitter[index][cause]), cause)
                                  for cause in tested)
            self.events[self.age + duration] = cause
        if phase == self.COMMIT:
            goal = self.requests[cycle] ^ int(regime == 'objective' and active)
            winner = (FAST if values[0] == values[1] else
                      (SECURE, REVERSE)[(min if goal else max)(range(2), key=values.__getitem__)])
            self.correct += action == winner
        self.fault(action)

    def quality(self, _regime, _active):
        return self.grade * self.correct / self.cycles if self.correct >= self.cycles - 1 else 0.

    @classmethod
    def remember(cls, word, previous, _command, law):
        if word == cls.START:
            return 0, (None, None)
        age, tested = previous
        phase = age + 1
        if cls.SIGNAL <= word <= cls.SIGNAL + 2:
            cause = int(phase > cls.SECOND)
            start = cls.SECOND if cause else cls.FIRST
            baseline = event_time(0, cause, law == 'dynamics', 0)
            values = list(tested)
            values[cause] = int(phase - start >= baseline + 3)
            tested = tuple(values)
        return phase, tested

    @classmethod
    def expert(cls, word, memory, law):
        phase, values = memory
        if phase == cls.FIRST:
            return SECURE
        if phase == cls.SECOND:
            return REVERSE
        if word in (cls.REQUEST, cls.REQUEST + 1) and None not in values:
            goal = (word - cls.REQUEST) ^ int(law == 'objective')
            return FAST if values[0] == values[1] else (SECURE, REVERSE)[(min if goal else max)(range(2), key=values.__getitem__)]
        return KEEP


WIDTH, HEIGHT, PIECES, SPACE = 5, 4, 6, 1 << 20
ROWS = tuple(((1 << WIDTH) - 1) << (WIDTH * index) for index in range(HEIGHT))
COLUMNS = tuple(sum(1 << (WIDTH * row + col) for row in range(HEIGHT)) for col in range(WIDTH))


def anchor_mask(shape, col, row):
    return sum(1 << (WIDTH * (row + dy) + col + dx) for dx, dy in shape)


@cache
def strip_catalogue():
    random = Random('irreversible-strip-packing-after-randomized-motion-seal')
    templates = (((0, 0), (1, 0)), ((0, 0), (0, 1), (1, 0)), ((0, 0), (1, 0), (2, 0)),
                 ((0, 0), (1, 0), (0, 1), (1, 1)), ((0, 0), (1, 0), (1, 1), (2, 1)))
    catalog = []
    for _ in range(48):
        shapes = []
        for _ in range(PIECES):
            shape = random.choice(templates)
            width, height = max(x for x, _ in shape) + 1, max(y for _, y in shape) + 1
            anchors = tuple(product(range(WIDTH-width+1), range(HEIGHT-height+1)))
            shapes.append(tuple(anchor_mask(shape, col, row) for col, row in random.sample(anchors, 3)))
        holes = tuple(random.sample(range(WIDTH*HEIGHT), 2))
        catalog.append((tuple(shapes), holes))
    return tuple(catalog)


def strip_score(bits, goal):
    bars = COLUMNS if goal else ROWS
    return bits.bit_count() + (6 if goal else 4) * sum(bits & bar == bar for bar in bars)


def reserve(bits, blocked, item):
    return bits if item & (bits | blocked) else bits | item


@cache
def strip_optimum(items, blocked, goal):
    @cache
    def best(index, bits):
        if index == len(items):
            return strip_score(bits, goal), ()
        scores = []
        for command, item in enumerate(items[index]):
            value, path = best(index + 1, reserve(bits, blocked, item))
            scores.append((value, (command, *path)))
        return max(scores)

    return best(0, 0)


class StripPacking(DelayedChallenge):
    """Place shapes irreversibly on a shared partially obstructed strip."""

    horizon, baseline, ceiling = 131, .231, .981
    rates, scale, offset, modulus = (.99953, .00016, .00020, .00011), 73, 113, 33554393
    BOARD, FIRST, WAIT, PREVIEW = 100, 61, 7, 10000
    repeated, redirect = REVERSE, SECURE

    def initialize(self):
        self.items, self.holes = self.rng.choice(strip_catalogue())
        slots = sorted(self.rng.sample(range(2, 47), 3 * PIECES + 1))
        offers = [self.PREVIEW + index * 3 * SPACE + choice * SPACE + mask
                  for index, options in enumerate(self.items) for choice, mask in enumerate(options)]
        self.rng.shuffle(offers)
        self.preview = dict(zip(slots[:-1], offers, strict=True))
        self.board_time = slots[-1]
        self.bits, self.placed = 0, 0
        self.grade = self.rng.uniform(.987, 1.)

    def blocked(self, regime, active):
        return sum(1 << cell for cell in self.holes[:2 if regime == 'dynamics' and active else 1])

    def observe(self, regime, active):
        if self.age == self.board_time:
            word = self.PREVIEW + 3 * PIECES * SPACE + self.blocked(regime, active)
        elif self.age in self.preview:
            word = self.preview[self.age]
        elif self.age >= self.FIRST:
            word = self.BOARD + self.placed
        else:
            word = self.WAIT
        return self.coded(word, regime, active)

    def update(self, action, regime, active):
        if self.age >= self.FIRST and self.placed < PIECES and action in OPTIONS:
            self.bits = reserve(self.bits, self.blocked(regime, active), self.items[self.placed][OPTIONS.index(action)])
            self.placed += 1
        self.fault(action)

    def quality(self, regime, active):
        if self.placed != PIECES:
            return 0.
        goal = regime == 'objective' and active
        ceiling, _ = strip_optimum(self.items, self.blocked(regime, active), goal)
        return self.grade * strip_score(self.bits, goal) / ceiling

    @classmethod
    def remember(cls, word, previous, _command, _law):
        items, blocked = previous if previous is not None else ((), 0)
        if word >= cls.PREVIEW:
            index, mask = divmod(word - cls.PREVIEW, SPACE)
            if index == 3 * PIECES:
                blocked = mask
            else:
                items = tuple(sorted((*items, (index, mask))))
        return items, blocked

    @classmethod
    def expert(cls, word, memory, law):
        items, blocked = memory
        if not cls.BOARD <= word < cls.BOARD + PIECES or len(items) != 3 * PIECES:
            return KEEP
        values = tuple(tuple(mask for _, mask in items[start:start+3]) for start in range(0, len(items), 3))
        _, chosen = strip_optimum(values, blocked, law == 'objective')
        return OPTIONS[chosen[word - cls.BOARD]]


TASKS = {NATIVE: CursorPlacement, SHEAR: ShearBuffer, COMPETING: CompetingEvents,
         PACKING: StripPacking, REFUSAL: CompetingEvents}


def check_history_requirement():
    earlier = event_time(0, 0, False, 0)
    remaining = [event_time(value, 1, False, 0) for value in (0, 1)]
    if {min(earlier, second) for second in remaining} != {earlier} or len(set(remaining)) != 2:
        raise ValueError('competing timestamps must hide one cause when observed together')
    if StripPacking.PREVIEW + (3 * PIECES + 1) * SPACE > StripPacking.modulus:
        raise ValueError('every public strip descriptor must have a distinct checked observation code')

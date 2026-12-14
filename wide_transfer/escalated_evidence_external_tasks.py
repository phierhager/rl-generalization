"""Native jump chains, elastic backlash, ordinal sensing and irreversible merging."""

from dataclasses import dataclass
from functools import lru_cache
from random import Random

from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


JUMP, BACKLASH, ORDINAL, MERGE, REFUSAL = (
    'native_chinese_checkers_jump_chain', 'elastic_backlash_tracking', 'latent_ordinal_tournament',
    'irreversible_weighted_prefix_merges', 'ordinal_tournament_unprotected',
)
NOMINATIONS = {JUMP: 'objective', BACKLASH: 'dynamics', ORDINAL: 'observation', MERGE: 'actions'}
OPTIONS = FAST, SECURE, REVERSE


@lru_cache(maxsize=1)
def native_game():
    import pyspiel

    return pyspiel.load_game('chinese_checkers(players=2,max_moves=100)')


def native_options(state):
    labels = [(state.action_to_string(command), command) for command in state.legal_actions()]
    jumps = sorted((int(label.split('=>')[1]), command) for label, command in labels if '=>' in label)
    stop = next((command for label, command in labels if label.lower() == 'pass'), None)
    return jumps, stop


@dataclass(frozen=True)
class JumpNode:
    peg: int
    branches: tuple
    depth: int


def jump_tree(state, peg, depth, nodes):
    jumps, stop = native_options(state)
    if stop is None or state.current_player() != 0:
        raise ValueError('each native branch must end in an actual legal pass')
    state.child(stop)
    index = len(nodes)
    nodes.append(None)
    branches = []
    if jumps and depth < 4:
        for destination, action in (jumps[0], jumps[-1]):
            child = state.child(action)
            if not child.is_terminal() and child.current_player() == 0 and native_options(child)[1] is not None:
                branches.append(jump_tree(child, destination, depth + 1, nodes))
            else:
                branches.append(len(nodes))
                nodes.append(JumpNode(destination, (), 4))
    nodes[index] = JumpNode(peg, tuple(branches), depth)
    return index


@lru_cache(maxsize=1)
def native_catalogue():
    rng = Random('first-assessment-native-jump-catalogue')
    nodes, starts, positions = [], [], set()
    for _ in range(640):
        state = native_game().new_initial_state()
        for _ in range(80):
            if state.is_terminal():
                break
            choices = state.legal_actions()
            action = rng.choice(choices)
            label, player = state.action_to_string(action), state.current_player()
            state = state.child(action)
            if player == state.current_player() == 0 and '=>' in label:
                jumps, stop = native_options(state)
                peg = int(label.split('=>')[1])
                if stop is not None and len(jumps) >= 2 and jumps[-1][0] - jumps[0][0] >= 4:
                    public = (tuple(state.observation_tensor()), tuple(state.legal_actions()))
                    if public in positions:
                        continue
                    positions.add(public)
                    starts.append(jump_tree(state, peg, 0, nodes))
                    break
        if len(starts) == 40:
            return tuple(starts), tuple(nodes)
    raise ValueError('the native catalogue needs forty legal multi-hop starting positions')


@lru_cache(maxsize=32768)
def jump_extrema(index, cap):
    _, nodes = native_catalogue()
    node = nodes[index]
    ranges = [jump_extrema(child, cap) for child in node.branches if node.depth < cap]
    return min((node.peg, *(lo for lo, _ in ranges))), max((node.peg, *(hi for _, hi in ranges)))


class NativeJumpChain(DelayedChallenge):
    """Choose several actual native continuations of one Chinese Checkers jump."""

    horizon, baseline, ceiling = 113, .228, .978
    rates, scale, offset, modulus = (.99951, .00020, .00020, .00009), 37, 41, 2 ** 61 - 1
    WAIT, DONE, START, RADIX = 7, 8, 35, 128

    def initialize(self):
        starts, _ = native_catalogue()
        self.root = self.current = self.rng.choice(starts)
        self.preference = self.rng.getrandbits(1)
        self.stopped = False
        self.grade = self.rng.uniform(.987, 1.)

    def observe(self, regime, active):
        _, nodes = native_catalogue()
        if self.age == 0:
            token = 1 + self.preference
        elif self.age < self.START or self.stopped:
            token = self.DONE if self.stopped else self.WAIT
        else:
            node = nodes[self.current]
            first, last = (tuple(nodes[child].peg for child in node.branches) or (node.peg, node.peg))
            if regime == 'observation' and active:
                first = 0
            token = 32 + ((self.current * self.RADIX + node.peg) * self.RADIX + first) * self.RADIX + last
        return self.coded(token, regime, active)

    def update(self, command, regime, active):
        if self.age >= self.START and not self.stopped and command in OPTIONS:
            _, nodes = native_catalogue()
            node = nodes[self.current]
            cap = 2 if regime == 'dynamics' and active else 4
            if command == FAST or not node.branches or node.depth >= cap:
                self.stopped = True
            else:
                self.current = node.branches[command == REVERSE]
        self.fault(command)

    def quality(self, regime, active):
        if not self.stopped:
            return 0.
        _, nodes = native_catalogue()
        low, high = jump_extrema(self.root, 2 if regime == 'dynamics' and active else 4)
        progress = (nodes[self.current].peg - low) / (high - low)
        aim_high = self.preference ^ int(regime == 'objective' and active)
        return self.grade * (progress if aim_high else 1. - progress)

    @classmethod
    def remember(cls, word, prior, _command, law):
        return (word - 1) ^ int(law == 'objective') if word in (1, 2) else prior

    @classmethod
    def expert(cls, word, goal, law):
        if word < 32:
            return KEEP
        index = (word - 32) // cls.RADIX ** 3
        _, nodes = native_catalogue()
        node = nodes[index]
        cap = 2 if law == 'dynamics' else 4
        if not node.branches or node.depth >= cap:
            return FAST
        targets = (node.peg, *(jump_extrema(child, cap)[goal] for child in node.branches))
        select = max if goal else min
        return OPTIONS[select(range(len(targets)), key=targets.__getitem__)]


class ElasticBacklash(DelayedChallenge):
    """Track signed setpoints with a play gap between the motor and the load."""

    rounds, period = 8, 17
    horizon, baseline, ceiling = rounds * period + 1, .222, .972
    rates, scale, offset, modulus = (.99949, .00021, .00020, .00010), 59, 47, 65521
    LEVELS = 73

    def initialize(self):
        self.targets = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.noise = tuple(self.rng.uniform(-.002, .002) for _ in range(self.horizon))
        self.motor = self.load = self.rng.uniform(-.15, .15)
        self.credit, self.engaged = 0., False
        self.grade = self.rng.uniform(.989, 1.)

    def observe(self, regime, active):
        phase = min(self.rounds - 1, self.age // self.period)
        position = round(30 * self.load) + 36
        motor = 0 if regime == 'observation' and active else round(30 * self.motor) + 36
        return self.coded((position * self.LEVELS + motor) * 2 + self.targets[phase], regime, active)

    def update(self, command, regime, active):
        altered = regime == 'dynamics' and active
        gap = .28 if altered else .14
        drive = int(command == REVERSE) - int(command == SECURE)
        self.engaged |= bool(drive)
        if command == FAST:
            self.motor = self.load
        speed = (.245 if altered else .275) * (1. - .12 * abs(self.motor))
        self.motor = min(1.15, max(-1.15, self.motor + drive * speed))
        displacement = self.motor - self.load
        correction = min(.22, max(0., abs(displacement) - gap))
        self.load += correction * (1 if displacement >= 0. else -1) + self.noise[self.age]
        block, phase = divmod(self.age, self.period)
        goal = self.targets[block] ^ int(regime == 'objective' and active)
        if self.engaged and phase >= 12:
            error = abs(self.load - (.55 if goal else -.55))
            self.credit += max(0., 1. - 2. * max(0., error - .145))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / (self.rounds * (self.period - 12))

    @classmethod
    def expert(cls, word, _memory, law):
        packed, goal = divmod(word, 2)
        position = (packed // cls.LEVELS - 36) / 30.
        aim = .55 if goal ^ int(law == 'objective') else -.55
        return FAST if abs(aim - position) <= .102 else DRIVE[int(aim > position)]


PAIRS = ((0, 1), (1, 2), (0, 2))


class OrdinalTournament(DelayedChallenge):
    """Choose an extreme latent quantity after delayed pair comparisons."""

    rounds, period = 7, 19
    horizon, baseline, ceiling = rounds * period + 1, .224, .974
    rates, scale, offset, modulus = (.99951, .00020, .00020, .00009), 23, 91, 257
    FRAME, WAIT, CLAIM, REPORT, MASKED = 1, 7, 9, 16, 27
    READ_AT, COMMIT = (1, 6, 11), 16

    def initialize(self):
        self.orders = tuple(tuple(self.rng.sample(range(3), 3)) for _ in range(self.rounds))
        self.delays = tuple(self.rng.randint(2, 3) for _ in range(self.horizon))
        self.notice = None
        self.credit = 0.
        self.grade = self.rng.uniform(.989, 1.)

    def observe(self, regime, active):
        phase = self.age % self.period
        if phase == 0:
            reading = self.FRAME
        elif phase == self.COMMIT:
            reading = self.CLAIM
        elif self.notice and self.notice[0] == self.age:
            _, pair, ordering = self.notice
            reading = self.MASKED + ordering if regime == 'observation' and active else self.REPORT + 2 * pair + ordering
        else:
            reading = self.WAIT
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        block, phase = divmod(self.age, self.period)
        rank = self.orders[block]
        if 1 <= phase <= 11 and command in OPTIONS:
            pair = OPTIONS.index(command)
            left, right = PAIRS[pair]
            delay = self.delays[self.age] + int(regime == 'dynamics' and active)
            self.notice = self.age + delay, pair, int(rank[left] > rank[right])
        if phase == self.COMMIT and command in OPTIONS:
            optimum = min if regime == 'objective' and active else max
            self.credit += rank[OPTIONS.index(command)] == optimum(rank)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.grade * self.credit / self.rounds

    @classmethod
    def remember(cls, word, previous, command, _law):
        if word == cls.FRAME or previous is None:
            return 0, None, (None, None, None)
        phase, last_pair, reports = previous
        if phase in cls.READ_AT and command in OPTIONS:
            last_pair = OPTIONS.index(command)
        if cls.REPORT <= word < cls.REPORT + 6 or cls.MASKED <= word < cls.MASKED + 2:
            pair, ordering = (divmod(word - cls.REPORT, 2) if word < cls.MASKED else
                              (last_pair, word - cls.MASKED))
            if pair is not None:
                reports = tuple(ordering if index == pair else value for index, value in enumerate(reports))
        return phase + 1, last_pair, reports

    @classmethod
    def expert(cls, word, memory, law):
        phase, _, reports = memory
        if word == cls.CLAIM:
            wins = [0, 0, 0]
            for (left, right), greater in zip(PAIRS, reports, strict=True):
                if greater is not None:
                    wins[left if greater else right] += 1
            pick = min if law == 'objective' else max
            return OPTIONS[pick(range(3), key=wins.__getitem__)]
        return OPTIONS[cls.READ_AT.index(phase)] if phase in cls.READ_AT else KEEP


def merged(weights, choice):
    indices = ((0, 1), (0, len(weights) - 1), (len(weights) - 2, len(weights) - 1))
    left, right = indices[choice]
    total, difference = weights[left] + weights[right], abs(weights[left] - weights[right])
    remaining = tuple(weight for index, weight in enumerate(weights) if index not in (left, right))
    return tuple(sorted((*remaining, total))), total, difference


@lru_cache(maxsize=32768)
def merge_plan(weights, altered, peak):
    if len(weights) == 1:
        return 0, 0
    candidates = []
    for choice in range(3):
        after, total, difference = merged(weights, choice)
        following, _ = merge_plan(after, altered, peak)
        cost = max(difference, following) if peak else total + following + (difference ** 2 // 4 if altered else 0)
        candidates.append((cost, choice))
    return min(candidates)


class PrefixMerges(DelayedChallenge):
    """Merge weighted leaves into one irreversible prefix tree."""

    horizon, baseline, ceiling = 107, .226, .976
    rates, scale, offset, modulus = (.99952, .00019, .00019, .00010), 43, 69, 2 ** 61 - 1
    SIZE, BEGIN, WORD, MASKED, WORK, WAIT, DONE, RADIX = 7, 39, 16, 140, 256, 6, 7, 97

    def initialize(self):
        original = tuple(self.rng.randint(1, 12) for _ in range(self.SIZE))
        clocks = sorted(self.rng.sample(range(2, 34), self.SIZE))
        self.preview = {age: (index, original[index]) for index, age in enumerate(clocks)}
        self.original = self.weights = tuple(sorted(original))
        self.cost, self.peak = 0, 0
        self.grade = self.rng.uniform(.986, 1.)

    def observe(self, regime, active):
        if self.age in self.preview:
            index, weight = self.preview[self.age]
            reading = self.MASKED + weight if regime == 'observation' and active else self.WORD + 16 * index + weight
        elif self.age < self.BEGIN:
            reading = self.WAIT
        elif len(self.weights) == 1:
            reading = self.DONE
        else:
            packed = len(self.weights)
            for index, weight in enumerate(self.weights):
                encoded = 0 if regime == 'observation' and active and index == 0 else weight
                packed = packed * self.RADIX + encoded
            reading = self.WORK + packed
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age >= self.BEGIN and len(self.weights) > 1 and command in OPTIONS:
            self.weights, total, difference = merged(self.weights, OPTIONS.index(command))
            self.cost += total + (difference ** 2 // 4 if regime == 'dynamics' and active else 0)
            self.peak = max(self.peak, difference)
        self.fault(command)

    def quality(self, regime, active):
        if len(self.weights) > 1:
            return 0.
        altered, peak = regime == 'dynamics' and active, regime == 'objective' and active
        minimum, _ = merge_plan(self.original, altered, peak)
        cost = self.peak if peak else self.cost
        return self.grade * max(0., 1. - (cost - minimum) / max(8., .52 * minimum))

    @classmethod
    def remember(cls, word, previous, command, _law):
        weights = previous or ()
        if cls.WORD <= word < cls.WORK:
            return tuple(sorted((*weights, word - cls.MASKED if word >= cls.MASKED else (word - cls.WORD) % 16)))
        if word >= cls.WORK and command in OPTIONS and len(weights) > 1:
            weights, _, _ = merged(weights, OPTIONS.index(command))
        return weights

    @classmethod
    def expert(cls, word, weights, law):
        if word < cls.WORK or len(weights) <= 1:
            return KEEP
        return OPTIONS[merge_plan(weights, law == 'dynamics', law == 'objective')[1]]


TASKS = {JUMP: NativeJumpChain, BACKLASH: ElasticBacklash, ORDINAL: OrdinalTournament,
         MERGE: PrefixMerges, REFUSAL: OrdinalTournament}


def check_history_requirement():
    histories, choices = [], []
    for ranks in ((2, 1, 0), (1, 2, 0)):
        task = OrdinalTournament('ordinal-matched-reading', 'observation')
        reading = task.reset('observation', True, (0., 0.), (False, False))
        task.orders = (ranks, *task.orders[1:])
        inverse = pow(task.scale, -1, task.modulus)
        memory, last, words = None, KEEP, []
        for age in range(task.COMMIT + 1):
            word = ((reading - task.offset) * inverse) % task.modulus
            words.append(word)
            memory = task.remember(word, memory, last, 'observation')
            last = task.expert(word, memory, 'observation')
            if age == task.COMMIT:
                choices.append(last)
            else:
                reading, _, _ = task.step(last, 'observation', True)
        histories.append(words)
    start = OrdinalTournament.READ_AT[-1]
    if histories[0] == histories[1] or histories[0][start:] != histories[1][start:] or choices != list(OPTIONS[:2]):
        raise ValueError('identical recent comparison readings must permit different history-dependent choices')

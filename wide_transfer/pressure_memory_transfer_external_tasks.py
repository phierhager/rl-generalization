"""New native, continuous, active-sensing and irreversible decision mechanisms."""

from collections import deque
from dataclasses import dataclass
from functools import cache
from itertools import combinations, product
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_klondike_tableau_planning'
WAVE = 'distributed_elastic_impedance_control'
SEARCH = 'stochastic_censored_interval_search'
FLOW = 'irreversible_edge_flow_balancing'
REFUSAL = 'edge_flow_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', WAVE: 'dynamics', SEARCH: 'observation', FLOW: 'actions'}
COMMANDS = FAST, SECURE, REVERSE


def deal_until_public(state, seed, *, altered=False):
    random = Random(seed)
    while state.is_chance_node():
        moves = state.legal_actions()
        index = random.randrange(len(moves))
        state.apply_action(moves[-1-index] if altered else moves[index])
    return state


def tableau_score(reading):
    foundation = next(line for line in reading.splitlines() if line.startswith('FOUNDATIONS')).split(':')[1].split()
    ranks = sum('A23456789TJQK'.index(card[0]) + 1 for card in foundation if len(card) == 2)
    face_down = reading.count('🂠')
    return 16 * ranks - face_down, ranks - 16 * face_down


@dataclass(frozen=True)
class Tableau:
    scores: tuple
    children: tuple


@cache
def klondike_catalogue():
    import pyspiel

    native = pyspiel.load_game('solitaire(depth_limit=85)')
    roots, nodes = [], []
    random = Random('independent-native-tableau-endgames')

    def tree(state, depth, deal, played, nodes_by_view):
        view = state.observation_string(0)
        key = view, played
        if key in nodes_by_view:
            return nodes_by_view[key]
        number = nodes_by_view[key] = len(nodes)
        nodes.append(None)
        moves = tuple(state.legal_actions()[:len(COMMANDS)]) if depth and not state.is_terminal() else ()
        branches = []
        for altered in (False, True):
            children = []
            for move in moves:
                next_played = (*played, move)
                child = deal_until_public(state.child(move), f'{deal}:{next_played}', altered=altered)
                children.append(tree(child, depth - 1, deal, next_played, nodes_by_view))
            branches.append(tuple(children))
        nodes[number] = Tableau(tableau_score(view), tuple(branches))
        return number

    @cache
    def range_at(node, changed, goal):
        choices = nodes[node].children[changed]
        if not choices:
            return (nodes[node].scores[goal],) * 2
        bounds = [range_at(child, changed, goal) for child in choices]
        return min(low for low, _ in bounds), max(high for _, high in bounds)

    for deal in range(240):
        state = deal_until_public(native.new_initial_state(), f'klondike-deal:{deal}')
        for move_no in range(random.randint(3, 10)):
            if state.is_terminal():
                break
            state.apply_action(random.choice(state.legal_actions()))
            deal_until_public(state, f'{deal}:lead:{move_no}')
        if state.is_terminal():
            continue
        root = tree(state, 3, f'klondike-tableau:{deal}', (), {})
        if all(low < high for changed, goal in product((False, True), range(2))
               for low, high in (range_at(root, changed, goal),)):
            roots.append(root)
            if len(roots) == 24:
                break
    if len(roots) != 24:
        raise ValueError('require 24 native tableaux with nonconstant continuation values under both objectives')
    return tuple(roots), tuple(nodes), range_at


class KlondikeTableau(DelayedChallenge):
    """Make three native legal decisions on a partly revealed Klondike tableau."""

    horizon, baseline, ceiling = 103, .214, .964
    rates, scale, offset, modulus = (.99946, .00021, .00019, .00014), 197, 37, 2147483647

    def initialize(self):
        roots, self.nodes, self.range_at = klondike_catalogue()
        self.root = self.node = self.rng.choice(roots)
        self.open = self.rng.randint(13, 41)

    def observe(self, regime, active):
        reading = 100 + self.node if self.age >= self.open else 1
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        choices = self.nodes[self.node].children[regime == 'dynamics' and active]
        if self.age >= self.open and command in COMMANDS and COMMANDS.index(command) < len(choices):
            self.node = choices[COMMANDS.index(command)]
        self.fault(command)

    def quality(self, regime, active):
        changed, goal = regime == 'dynamics' and active, int(regime == 'objective' and active)
        if self.nodes[self.node].children[changed]:
            return 0.
        low, high = self.range_at(self.root, changed, goal)
        return max(0., min(1., (self.nodes[self.node].scores[goal] - low) / (high - low)))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < 100:
            return KEEP
        _, nodes, range_at = klondike_catalogue()
        changed, goal = law == 'dynamics', int(law == 'objective')
        choices = nodes[reading - 100].children[changed]
        return COMMANDS[max(range(len(choices)), key=lambda i: range_at(choices[i], changed, goal)[1])] if choices else KEEP


class ElasticWaveguide(DelayedChallenge):
    """Set boundary impedance with a noisy, delayed return from the source."""

    horizon, baseline, ceiling = 103, .228, .978
    rates, scale, offset, modulus = (.99951, .00023, .00017, .00009), 73, 211, 65537
    impedances = .5, 1., 2.
    travel = 7

    def initialize(self):
        self.forward = deque([(0., 1)] * self.travel)
        self.backward = deque([0.] * self.travel)
        self.inlet = tuple(self.rng.uniform(-.85, .85) for _ in range(self.horizon))
        self.media = tuple(self.rng.randrange(3) for _ in range(self.horizon // 5 + 1))
        self.credit_queue = deque([(0., 0.)] * self.travel)
        self.earned = self.available = 0.

    def material(self, regime, active):
        kind = self.forward[0][1]
        return (kind + 1) % 3 if regime == 'dynamics' and active else kind

    def observe(self, regime, active):
        level, _ = self.forward[0]
        position = max(0, min(40, round(20 + 20 * level)))
        returning = max(0, min(16, round(8 + 12 * self.backward[0])))
        if regime == 'observation' and active:
            position = 5 * (position // 5)
        return self.coded(100 + 51 * position + 3 * returning + self.forward[0][1], regime, active)

    def update(self, command, regime, active):
        material = self.impedances[self.material(regime, active)]
        pulse, _ = self.forward.popleft()
        returning = self.backward.popleft()
        delayed, available = self.credit_queue.popleft()
        self.earned += delayed
        self.available += available
        credit, reflect = 0., 1.
        if command in COMMANDS:
            chosen = self.impedances[COMMANDS.index(command)]
            reflect = (material - chosen) / (material + chosen)
            if regime == 'objective' and active:
                scale = max(((material - option) / (material + option)) ** 2 for option in self.impedances)
                credit = reflect ** 2 / scale
            else:
                credit = 1. - reflect ** 2
        self.backward.append(.88 * reflect * pulse)
        self.forward.append((self.inlet[self.age] + .24 * returning, self.media[self.age // 5]))
        self.credit_queue.append((credit * pulse ** 2, pulse ** 2))
        self.fault(command)

    def quality(self, _regime, _active):
        return min(1., self.earned / self.available) if self.available else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        level = (reading - 100) % 3
        if law == 'dynamics':
            level = (level + 1) % 3
        if law == 'objective':
            material = cls.impedances[level]
            level = max(range(3), key=lambda i: abs((material-cls.impedances[i]) / (material+cls.impedances[i])))
        return COMMANDS[level]


class CensoredInterval(DelayedChallenge):
    """Narrow a latent integer by calibrated queries on the currently reachable interval."""

    rounds, period = 4, 25
    horizon, baseline, ceiling = rounds * period + 1, .220, .970
    rates, scale, offset, modulus = (.99947, .00020, .00019, .00014), 23, 31, 2053

    def initialize(self):
        self.target = self.rng.randrange(16)
        self.bias = tuple(self.rng.getrandbits(1) for _ in range(self.rounds))
        self.noise = tuple(self.rng.random() < .035 for _ in range(self.horizon))
        self.low, self.high = 0, 16
        self.report = 0
        self.committed = 0

    def observe(self, regime, active):
        stage = self.age % self.period
        report = self.report
        if regime == 'observation' and active and report:
            report = 1 + (report - 1) % 2
        return self.coded(8 * stage + report, regime, active)

    def update(self, command, regime, active):
        block, stage = divmod(self.age, self.period)
        midpoint = (self.high + self.low) // 2
        self.report = 0
        if stage == self.period - 1:
            if command == FAST:
                self.high = midpoint
            elif command == SECURE:
                self.low = midpoint
            self.committed += command in (FAST, SECURE)
        elif 0 < stage < self.period - 2 and command in (FAST, SECURE):
            goal_shift = regime == 'objective' and active
            threshold = 16 - midpoint if goal_shift else midpoint
            high = self.target >= threshold
            reversed_comparator = (regime == 'dynamics' and active and block % 2 == 0)
            bit = (self.bias[block] ^ self.noise[self.age])
            if command == FAST:
                bit ^= high ^ reversed_comparator
            self.report = 1 + 2 * (command == SECURE) + bit
        self.fault(command)

    def quality(self, regime, active):
        goal = 15 - self.target if regime == 'objective' and active else self.target
        return float(self.committed == self.rounds and self.low == goal and self.high == goal + 1)

    @classmethod
    def remember(cls, reading, memory, command, law):
        stage, report = divmod(reading, 8)
        block, counts, votes = memory or (0, (0, 0), (0, 0))
        if stage == 0 and memory is not None:
            return block + 1, (0, 0), (0, 0)
        if report and command in (FAST, SECURE):
            channel = int(command == SECURE) if law == 'observation' else (report - 1) // 2
            bit = (report - 1) % 2
            counts = tuple(count + (index == channel) for index, count in enumerate(counts))
            votes = tuple(vote + (2 * bit - 1) * (index == channel) for index, vote in enumerate(votes))
        return block, counts, votes

    @classmethod
    def expert(cls, reading, memory, law):
        stage = reading // 8
        if stage == cls.period - 1:
            block, _, votes = memory
            high = (votes[0] > 0) ^ (votes[1] > 0) ^ (law == 'dynamics' and block % 2 == 0) ^ (law == 'objective')
            return SECURE if high else FAST
        return FAST if memory[1][0] <= memory[1][1] else SECURE


@cache
def flow_graph(index):
    edges = list(combinations(range(5), 2))
    Random(f'public-edge-topologies:{index}').shuffle(edges)
    return tuple(edges[:8])


def flow_balance(edges, choices, altered):
    balance = [0] * 5
    for i, ((left, right), decision) in enumerate(zip(edges, choices, strict=True)):
        change = (1 + int(altered and i % 3 == 0)) * decision
        balance[left] += change
        balance[right] -= change
    return tuple(balance)


def flow_code(balance):
    return sum((unit + 8) * 17 ** vertex for vertex, unit in enumerate(balance))


@cache
def flow_plan(index, code, altered):
    for choices in product((-1, 1), repeat=8):
        if flow_code(flow_balance(flow_graph(index), choices, altered)) == code:
            return choices
    raise ValueError('the public edge catalogue and announced balance must admit an orientation')


class EdgeFlow(DelayedChallenge):
    """Orient one edge at a time to achieve a desired signed flow at every vertex."""

    horizon, baseline, ceiling = 107, .225, .975
    rates, scale, offset, modulus = (.99953, .00018, .00019, .00010), 193, 23, 2147483647
    origin, stride = 15, 9
    step_code, graph_code = 20000000, 1500000

    def initialize(self):
        self.index = self.rng.randrange(12)
        self.positions = flow_graph(self.index)
        self.seed_choices = tuple(self.rng.choice((-1, 1)) for _ in self.positions)
        self.oriented = [0] * len(self.positions)

    def objective(self, regime, active):
        choices = self.seed_choices
        if regime == 'objective' and active:
            choices = tuple(-choice if index in (0, 2, 4, 6) else choice for index, choice in enumerate(choices))
        return flow_balance(self.positions, choices, regime == 'dynamics' and active)

    def observe(self, regime, active):
        if 0 <= self.age < len(self.positions):
            left, right = self.positions[self.age]
            code = 100 + 25 * self.age + 5 * left + right
        elif self.age > self.origin and (self.age - self.origin) % self.stride == 0:
            index = (self.age - self.origin) // self.stride - 1
            code = self.step_code + index
        else:
            code = 1000 + self.graph_code * self.index + flow_code(self.objective(regime, active))
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        if self.age > self.origin and (self.age - self.origin) % self.stride == 0:
            index = (self.age - self.origin) // self.stride - 1
            if index < len(self.positions) and command in (FAST, SECURE):
                self.oriented[index] = 1 if command == SECURE else -1
        self.fault(command)

    def quality(self, regime, active):
        if not all(self.oriented):
            return 0.
        desired = self.objective(regime, active)
        achieved = flow_balance(self.positions, self.oriented, regime == 'dynamics' and active)
        return float(desired == achieved)

    @classmethod
    def remember(cls, reading, plan, _command, law):
        if 1000 <= reading < cls.step_code:
            index, code = divmod(reading - 1000, cls.graph_code)
            return flow_plan(index, code, law == 'dynamics')
        return plan

    @classmethod
    def expert(cls, reading, plan, _law):
        if cls.step_code <= reading < cls.step_code + 8:
            return SECURE if plan[reading - cls.step_code] > 0 else FAST
        return KEEP


TASKS = {NATIVE: KlondikeTableau, WAVE: ElasticWaveguide, SEARCH: CensoredInterval, FLOW: EdgeFlow, REFUSAL: EdgeFlow}

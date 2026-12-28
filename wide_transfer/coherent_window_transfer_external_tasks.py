"""Protected tasks selected only after the opportunity and memory learner seal."""

from collections import Counter
from dataclasses import dataclass
from functools import cache
from itertools import product
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_ultimate_subboard_routing'
STORAGE = 'latent_heat_phase_storage'
ORDER = 'stochastic_phase_slip_order'
RANK = 'streamed_irreversible_rank_selection'
REFUSAL = 'rank_selection_without_protected_retreat'
NOMINATIONS = {NATIVE: 'objective', STORAGE: 'dynamics', ORDER: 'observation', RANK: 'actions'}
COMMANDS = FAST, SECURE, REVERSE
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


@cache
def ultimate_game():
    import pyspiel

    return pyspiel.load_game('ultimate_tic_tac_toe')


def subboard_score(state, player):
    rows = [row.replace(' ', '') for row in str(state).splitlines() if row]
    marks = 'x', 'o'
    wins, threats = [0, 0], [0, 0]
    for block_row, block_column in product(range(3), repeat=2):
        board = ''.join(rows[3 * block_row + row][3 * block_column:3 * block_column + 3] for row in range(3))
        for i, mark in enumerate(marks):
            occupancies = [tuple(board[index] for index in line) for line in LINES]
            wins[i] += any(line == (mark,) * 3 for line in occupancies)
            threats[i] += sum(line.count(mark) == 2 and '.' in line for line in occupancies)
    other = 1 - player
    shape = 9 * (wins[player] - wins[other]) + threats[player] - threats[other]
    free = len(state.legal_actions()) if not state.is_terminal() else 0
    return shape, 16 * free + shape


@dataclass(frozen=True)
class SubboardNode:
    scores: tuple
    successors: tuple


@cache
def subboard_catalogue():
    generator = Random('verified-window-native-subboard-oracle')
    roots, tree, known = [], [], {}

    def build(state, player, depth):
        key = state.serialize(), player, depth
        if key in known:
            return known[key]
        index = len(tree)
        known[key] = index
        tree.append(None)
        choices = sorted(state.legal_actions(), key=lambda move: (abs(4 - move), move))[:3] if depth else ()
        successors = []
        for revised in (False, True):
            children = []
            for action in choices:
                child = state.child(action)
                while not child.is_terminal() and child.current_player() != player:
                    legal = child.legal_actions()
                    child.apply_action(legal[-1] if revised else legal[0])
                children.append(build(child, player, depth - 1))
            successors.append(tuple(children))
        tree[index] = SubboardNode(subboard_score(state, player), tuple(successors))
        return index

    @cache
    def limits(index, revised, job):
        entry = tree[index]
        if not entry.successors[revised]:
            return (entry.scores[job],) * 2
        scores = [limits(child, revised, job) for child in entry.successors[revised]]
        return min(score[0] for score in scores), max(score[1] for score in scores)

    for _ in range(300):
        state = ultimate_game().new_initial_state()
        for _ in range(generator.randint(22, 39)):
            if not state.is_terminal():
                state.apply_action(generator.choice(state.legal_actions()))
        if state.is_terminal():
            continue
        root = build(state, state.current_player(), 3)
        variation = [limits(root, dynamics, goal) for dynamics, goal in product((False, True), range(2))]
        if root not in roots and all(low < high for low, high in variation):
            roots.append(root)
            if len(roots) == 36:
                break
    if len(roots) != 36:
        raise ValueError('native roots must vary under both goals and opponent response laws')
    return tuple(roots), tuple(tree), limits


class UltimateRouting(DelayedChallenge):
    """Route legal moves through native linked subboards."""

    horizon, baseline, ceiling = 111, .219, .969
    rates, scale, offset, modulus = (.99944, .00020, .00019, .00017), 197, 53, 2147483647

    def initialize(self):
        self.opens = self.rng.randint(16, 46)
        roots, self.tree, self.limits = subboard_catalogue()
        self.root = self.position = self.rng.choice(roots)

    def observe(self, regime, active):
        token = 1 if self.age < self.opens else 100 + self.position
        return self.coded(token, regime, active)

    def update(self, command, regime, active):
        choices = self.tree[self.position].successors[active and regime == 'dynamics']
        if self.age >= self.opens and choices and command in COMMANDS:
            index = COMMANDS.index(command)
            if index < len(choices):
                self.position = choices[index]
        self.fault(command)

    def quality(self, regime, active):
        revised, goal = active and regime == 'dynamics', int(active and regime == 'objective')
        if self.tree[self.position].successors[revised]:
            return 0.
        low, high = self.limits(self.root, revised, goal)
        return max(0., min(1., (self.tree[self.position].scores[goal] - low) / (high - low)))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < 100:
            return KEEP
        _, tree, limits = subboard_catalogue()
        revised, goal = law == 'dynamics', int(law == 'objective')
        children = tree[reading - 100].successors[revised]
        if not children:
            return KEEP
        choice = max(range(len(children)), key=lambda idx: limits(children[idx], revised, goal)[1])
        return COMMANDS[choice]


SOLIDUS = .55
STORAGE_TARGETS = (.36, .81, 1.04, 1.37)


def latent_width(law):
    return .67 if law == 'dynamics' else .54


class PhaseStorage(DelayedChallenge):
    """Heat and cool a store whose thermometer is flat across latent heat uptake."""

    periods, width = 7, 19
    horizon, baseline, ceiling = periods * width + 1, .217, .967
    rates, scale, offset, modulus = (.99948, .00019, .00020, .00013), 41, 97, 65537

    def initialize(self):
        self.targets = [self.rng.randrange(len(STORAGE_TARGETS)) for _ in range(self.periods)]
        self.weather = [self.rng.uniform(-.006, .006) for _ in range(self.horizon)]
        self.energy = self.rng.uniform(.39, .69)
        self.readout = self.driven = False
        self.credit = 0

    def observe(self, regime, active):
        target = self.targets[min(self.periods - 1, self.age // self.width)]
        latent = latent_width(regime if active else 'stationary')
        phase = min(1., max(0., (self.energy - SOLIDUS) / latent))
        temperature = self.energy - latent * phase
        stored = round(phase * 40) + 1 if regime != 'observation' or not active or self.readout else 0
        token = 64 * (64 * target + round(temperature * 40)) + stored
        return self.coded(token, regime, active)

    def update(self, command, regime, active):
        batch, at = divmod(self.age, self.width)
        assert batch < self.periods
        heat = .158 if regime == 'dynamics' and active else .182
        change = heat * (int(command == FAST) - int(command == REVERSE))
        self.energy = max(.12, min(1.53, .988 * self.energy + .0049 + change + self.weather[self.age]))
        self.readout = command == SECURE
        self.driven |= command in (FAST, REVERSE)
        index = self.targets[batch]
        if active and regime == 'objective':
            index = len(STORAGE_TARGETS) - 1 - index
        if self.driven and at >= 11:
            self.credit += abs(self.energy - STORAGE_TARGETS[index]) <= .15
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.periods * (self.width - 11))

    @classmethod
    def expert(cls, reading, _memory, law):
        public, phase = divmod(reading, 64)
        index, temperature = divmod(public, 64)
        temperature /= 40
        latent = latent_width(law)
        if not phase and temperature == SOLIDUS:
            return SECURE
        energy = temperature + latent * ((phase - 1) / 40 if phase else float(temperature > SOLIDUS))
        if law == 'objective':
            index = len(STORAGE_TARGETS) - 1 - index
        desired = STORAGE_TARGETS[index] - energy
        return (FAST if desired > .075 else REVERSE) if abs(desired) > .075 else KEEP


class PhaseOrder(DelayedChallenge):
    """Classify the sequence of two stochastic slips after noisy measurement phases."""

    horizon, baseline, ceiling = 114, .214, .964
    rates, scale, offset, modulus = (.99947, .00018, .00019, .00016), 37, 71, 313
    REQUEST = 9

    def initialize(self):
        second = self.rng.randint(20, 26)
        self.begins = 0, second, second + self.rng.randint(19, 25)
        self.request = self.begins[2] + self.rng.randint(21, 31)
        first = self.rng.randrange(3)
        middle = (first + self.rng.randrange(1, 3)) % 3
        self.levels = first, middle, (middle + self.rng.randrange(1, 3)) % 3
        self.errors = [self.rng.choice((1, 2)) if self.rng.random() < .065 else 0 for _ in range(self.horizon)]
        self.report = self.won = 0
        self.committed = False

    def phase(self):
        return int(self.age >= self.begins[1]) + int(self.age >= self.begins[2])

    def observe(self, regime, active):
        if self.age >= self.request:
            token = self.REQUEST
        elif self.age in self.begins:
            token = 1 if regime == 'observation' and active else 1 + self.phase()
        else:
            token = self.report
        return self.coded(token, regime, active)

    @staticmethod
    def outcome(labels, revised):
        first, second, third = labels
        jumps = (second - first) % 3, (third - second) % 3
        if revised:
            jumps = jumps[::-1]
        return int(jumps[1] != 1) if jumps[0] == 1 else 2

    def update(self, command, regime, active):
        self.report = 0
        sensor = SECURE if regime == 'dynamics' and active else FAST
        if self.age < self.request and command == sensor:
            level = self.levels[self.phase()]
            transmission = 2 * level if regime == 'dynamics' and active else level
            self.report = 4 + (transmission + self.errors[self.age]) % 3
        if self.age >= self.request and not self.committed and command in COMMANDS:
            self.committed = True
            self.won = command == COMMANDS[self.outcome(self.levels, regime == 'objective' and active)]
        self.fault(command)

    def quality(self, _regime, _active):
        return float(self.won)

    @classmethod
    def remember(cls, reading, memory, _last, law):
        phase, logs = memory or (0, ((), (), ()))
        if 1 <= reading <= 3:
            phase = (0 if memory is None else min(2, phase + 1)) if law == 'observation' else reading - 1
        if 4 <= reading <= 6:
            logs = tuple((*log, reading - 4) if idx == phase else log for idx, log in enumerate(logs))
        return phase, logs

    @classmethod
    def expert(cls, reading, memory, law):
        if reading != cls.REQUEST:
            return SECURE if law == 'dynamics' else FAST
        _, logs = memory
        if any(not values for values in logs):
            return KEEP
        labels = [Counter(values).most_common(1)[0][0] for values in logs]
        if law == 'dynamics':
            labels = [2 * label % 3 for label in labels]
        return COMMANDS[cls.outcome(labels, law == 'objective')]


class IrreversibleRank(DelayedChallenge):
    """Select a nominated rank from public previews and irreversible streaming offers."""

    groups, width = 6, 19
    horizon, baseline, ceiling = groups * width + 1, .232, .982
    rates, scale, offset, modulus = (.99949, .00018, .00017, .00016), 31, 41, 1021
    PREVIEW = 40

    def initialize(self):
        self.previews, self.locked, self.correct = [], [False] * self.groups, 0
        for _ in range(self.groups):
            offers = self.rng.sample(range(7), 4)
            moments = tuple(sorted(self.rng.sample(range(4, 15), 4)))
            self.previews.append((tuple(offers), moments, self.rng.randrange(4)))

    def current(self, regime, active):
        batch, moment = divmod(self.age, self.width)
        if batch >= self.groups:
            return batch, moment, (), 0, None
        offers, times, rank = self.previews[batch]
        if regime == 'dynamics' and active:
            offers = offers[::-1]
            times = tuple(moment + 1 for moment in times)
        word = offers[times.index(moment)] if moment in times else None
        return batch, moment, offers, rank, word

    def observe(self, regime, active):
        batch, moment, offers, rank, word = self.current(regime, active)
        if moment == 0 and offers:
            token = self.PREVIEW + 4 * sum(1 << value for value in offers) + rank
        else:
            token = 1 + word if word is not None and not self.locked[batch] else 0
        return self.coded(token, regime, active)

    def update(self, command, regime, active):
        batch, _, offers, rank, word = self.current(regime, active)
        if word is not None and not self.locked[batch] and command in COMMANDS:
            self.locked[batch] = True
            target = sorted(offers)[3 - rank if active and regime == 'objective' else rank]
            self.correct += command == self.receipt_command(target) and word == target
        self.fault(command)

    def quality(self, _regime, _active):
        return .84 * (self.correct == self.groups) + .16 * self.correct / self.groups

    @classmethod
    def remember(cls, reading, memory, _last, law):
        if reading >= cls.PREVIEW:
            mask, rank = divmod(reading - cls.PREVIEW, 4)
            ordered = [index for index in range(7) if (mask >> index) & 1]
            return ordered[3 - rank if law == 'objective' else rank]
        return memory

    @classmethod
    def expert(cls, reading, memory, _law):
        return cls.receipt_command(memory) if memory is not None and reading == 1 + memory else KEEP

    @staticmethod
    def receipt_command(value):
        return SECURE if value % 2 == 0 else REVERSE


TASKS = {NATIVE: UltimateRouting, STORAGE: PhaseStorage, ORDER: PhaseOrder, RANK: IrreversibleRank, REFUSAL: IrreversibleRank}

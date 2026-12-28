"""Held-out folded dynamics, particle transport, storage wear and Phantom Go."""

from functools import cache
from itertools import product
from math import exp, tanh
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as qualification
from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS, PROGRAMS, ScheduledCommitments, normalized
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge


FOLD = 'stochastic_delayed_folded_map_control'
FLOW = 'stochastic_two_lane_particle_exclusion'
WEAR = 'irreversible_neighbor_write_disturbance'
PHANTOM = 'native_phantom_go_hidden_occupancy'
REFUSAL = 'folded_map_without_verified_retreat'
NOMINATIONS = {name: 'observation' for name in (FOLD, FLOW, WEAR, PHANTOM)}


class AffineReadout(DelayedChallenge):
    @classmethod
    def decode_observation(cls, code):
        return (code - cls.offset) * pow(cls.scale, -1, cls.modulus) % cls.modulus


def encode(value, radius, bins):
    return min(bins - 1, max(0, round((bins - 1) * (1 + value / radius) / 2)))


def decode(value, radius, bins):
    return radius * (2 * value / (bins - 1) - 1)


class FoldedMap(AffineReadout):
    """Stabilize an expanding and folding state with a two-decision actuator delay."""

    horizon, baseline, ceiling = 133, .228, .978
    scale, offset, modulus = 181, 1279, 1_000_003
    rates = (.99951, .00020, .00019, .00010)
    bins, drift_bins = 81, 11
    command, reference = (-.43, 0., .43, 0.), (-.62, -.19, .26, .61)

    def initialize(self):
        self.position = self.rng.uniform(-.78, .78)
        self.drift, self.total = 0., 0.
        self.queue = (3, 3)
        target = self.rng.randrange(len(self.reference))
        self.stream = []
        for _ in range(self.horizon):
            if self.rng.random() < .16:
                target = self.rng.randrange(len(self.reference))
            self.stream.append((target, self.rng.uniform(-.013, .013), self.rng.uniform(.986, 1.)))

    @classmethod
    def motion(cls, position, drift, force, law):
        slope = 1.96 if law == 'dynamics' else 1.80
        value = slope * (.53 - abs(position + .09)) + drift + cls.command[force]
        return min(1., max(-1., value))

    @classmethod
    def costs(cls, position, drift, queue, target, law):
        for action in queue:
            position = cls.motion(position, drift, action, law)
            drift *= .85
        goal = cls.reference[(target + int(law == 'objective')) % len(cls.reference)]
        return tuple((cls.motion(position, drift, index, law) - goal)**2 + .13*abs(force)
                     for index, force in enumerate(cls.command[:len(COMMANDS)]))

    def observe(self, regime, active):
        target, _, _ = self.stream[self.age]
        position, drift = encode(self.position, 1., self.bins), encode(self.drift, .12, self.drift_bins)
        old, recent = self.queue
        word = (((target * 4 + old) * 4 + recent) * self.bins + position) * self.drift_bins + drift
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        target, disturbance, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        action = COMMANDS.index(command) if command in COMMANDS else 3
        if action < len(COMMANDS):
            scores = self.costs(self.position, self.drift, self.queue, target, law)
            self.total += grade * exp(-3.2*(scores[action]-min(scores)))
        older, recent = self.queue
        self.position = self.motion(self.position, self.drift, older, law)
        self.drift = .85*self.drift + disturbance
        self.queue = recent, action
        self.fault(command)

    def quality(self, _law, _active):
        return self.total / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        word, drift = divmod(word, cls.drift_bins)
        word, position = divmod(word, cls.bins)
        word, recent = divmod(word, 4)
        target, older = divmod(word, 4)
        scores = cls.costs(decode(position, 1., cls.bins), decode(drift, .12, cls.drift_bins),
                           (older, recent), target, law)
        return COMMANDS[min(range(len(scores)), key=scores.__getitem__)]


class ParticleExclusion(AffineReadout):
    """Route stochastic local hops while occupied neighboring sites block motion."""

    horizon, baseline, ceiling = 127, .220, .970
    scale, offset, modulus = 97, 701, 65_537
    rates = (.99951, .00020, .00018, .00011)
    sites, lane_words = 4, 16
    strength = ((.75, .20), (.48, .48), (.20, .75), (.38, .38))

    def initialize(self):
        self.lanes = [self.rng.randrange(1, self.lane_words), self.rng.randrange(1, self.lane_words)]
        self.queued, self.total, self.stream = 3, 0., []
        congestion = 0
        for _ in range(self.horizon):
            if self.rng.random() < .22:
                congestion = self.rng.randrange(3)
            self.stream.append((congestion, tuple(tuple(self.rng.random() for _ in range(self.sites + 1))
                                                  for _ in range(2)), self.rng.uniform(.984, 1.)))

    @classmethod
    def scores(cls, lanes, queued, condition, law):
        force = cls.strength[queued]
        score = []
        for action in cls.strength[:len(COMMANDS)]:
            total = 0.
            for line, (word, prior, offered) in enumerate(zip(lanes, force, action, strict=True)):
                gaps = (word & ~(word >> 1)).bit_count()
                outflow = (word >> (cls.sites - 1)) & 1
                weight = (.72 + .3*(condition == line)) if law != 'objective' else (1.23 - .47*(condition == line))
                switch = 1.35 if law == 'dynamics' else 1.
                total += weight*(.30*gaps + .74*outflow)*offered*switch - .24*(offered-prior)**2
            score.append(total)
        return score

    def observe(self, law, active):
        condition, _, _ = self.stream[self.age]
        left, right = self.lanes
        if law == 'observation' and active:
            left, right = right, left
        word = (((condition * 4 + self.queued) * self.lane_words + left) * self.lane_words + right)
        return self.coded(word, law, active)

    def update(self, command, regime, active):
        condition, random_tape, grade = self.stream[self.age]
        law = regime if active else 'stationary'
        choice = COMMANDS.index(command) if command in COMMANDS else 3
        if choice < len(COMMANDS):
            scores = self.scores(self.lanes, self.queued, condition, law)
            self.total += grade * exp(3.7*(scores[choice]-max(scores)))
        for side, (particles, flow, transitions) in enumerate(zip(self.lanes, self.strength[self.queued], random_tape, strict=True)):
            if law == 'dynamics':
                flow *= .72 if side == condition else 1.16
            exit_lane = 1 << (self.sites - 1)
            if transitions[0] < flow:
                particles &= ~exit_lane
            for site in range(self.sites - 2, -1, -1):
                before = 1 << site
                if particles & before and not particles & (before << 1) and transitions[site + 1] < flow:
                    particles ^= before | (before << 1)
            if transitions[-1] < .36 + .23*(condition == side):
                particles |= 1
            self.lanes[side] = particles
        self.queued = choice
        self.fault(command)

    def quality(self, _law, _active):
        return self.total / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        word, right = divmod(word, cls.lane_words)
        word, left = divmod(word, cls.lane_words)
        condition, queued = divmod(word, 4)
        lanes = (right, left) if law == 'observation' else (left, right)
        scores = cls.scores(lanes, queued, condition, law)
        return COMMANDS[max(range(len(scores)), key=scores.__getitem__)]


class NeighborWear(AffineReadout):
    """Allocate writes across banks with permanent neighbor disturbance."""

    horizon, baseline, ceiling = 119, .231, .981
    scale, offset, modulus = 137, 1967, 65_537
    rates = (.99950, .00020, .00020, .00010)
    wear_bins = 7

    def initialize(self):
        self.damage = [self.rng.randrange(2) for _ in range(3)]
        self.queued, self.yield_total, self.jobs = 3, 0., []
        for _ in range(self.horizon):
            self.jobs.append((self.rng.randrange(3), self.rng.random(), self.rng.uniform(.986,1.0)))

    @classmethod
    def cost(cls, damage, select, demand, queued, law):
        neighbor = (select + (2 if law == 'dynamics' else 1)) % len(damage)
        projected = tuple(value + .4*(index == select) + .7*(index == neighbor)
                          for index, value in enumerate(damage))
        maximum = max(projected) if law == 'objective' else .4*projected[select] + .6*projected[neighbor]
        return .42*(select != demand) + .12*(select == queued) + .30*maximum

    def observe(self, law, active):
        demand, _, _ = self.jobs[self.age]
        word = demand * 4 + self.queued
        for value in self.damage:
            word = word * self.wear_bins + value
        if law == 'observation' and active and self.age % 3 == 0:
            return self.coded(word + self.modulus // 3, law, active)
        return self.coded(word, law, active)

    @classmethod
    def decode_observation(cls, code):
        decoded = super().decode_observation(code)
        return decoded - cls.modulus // 3 if decoded >= cls.modulus // 3 else decoded

    def update(self, command, regime, active):
        demand, random, grade = self.jobs[self.age]
        law = regime if active else 'stationary'
        choice = COMMANDS.index(command) if command in COMMANDS else 3
        if choice < len(COMMANDS):
            scores = [self.cost(self.damage, index, demand, self.queued, law) for index in range(len(COMMANDS))]
            self.yield_total += grade * exp(-4.5*(scores[choice]-min(scores)))
        if self.queued < len(COMMANDS) and random < .075:
            bank = (self.queued + (2 if law == 'dynamics' else 1)) % len(self.damage)
            self.damage[bank] = min(self.wear_bins - 1, self.damage[bank] + 1)
        self.queued = choice
        self.fault(command)

    def quality(self, _law, _active):
        return self.yield_total / (self.horizon - 1)

    @classmethod
    def expert(cls, word, _memory, law):
        bank_damage = []
        for _ in COMMANDS:
            word, value = divmod(word, cls.wear_bins)
            bank_damage.append(value)
        demand, queued = divmod(word, 4)
        damage = bank_damage[::-1]
        return min(COMMANDS, key=lambda action: cls.cost(damage, COMMANDS.index(action), demand, queued, law))


@cache
def phantom_board(profile):
    import pyspiel

    game = pyspiel.load_game('phantom_go', {'board_size': 5, 'komi': .5, 'max_game_length': 50})
    board = game.new_initial_state()
    rng = Random(f'phantom-occupancy:{profile}')
    for _ in range(6 + profile % 4):
        board.apply_action(rng.choice(board.legal_actions()[:-1]))
    return board


def phantom_value(profile, law, program):
    board = phantom_board(profile).clone()
    player = board.current_player()
    rng = Random(f'phantom-visible-replies:{profile}')
    for command in program:
        if board.is_terminal():
            break
        options = board.legal_actions()[:-1]
        if not options:
            options = board.legal_actions()
        board.apply_action(options[command * (len(options) - 1) // (len(COMMANDS) - 1)])
        for _ in range(4):
            if board.is_terminal() or board.current_player() == player:
                break
            options = board.legal_actions()[:-1] or board.legal_actions()
            if law == 'dynamics':
                weights = [4 if 1 <= move // 5 <= 3 and 1 <= move % 5 <= 3 else 1 for move in options]
                response = rng.choices(options, weights=weights, k=1)[0]
            else:
                response = rng.choice(options)
            board.apply_action(response)
        if not board.is_terminal() and board.current_player() != player:
            return -1.
    if board.is_terminal():
        return 20.*board.returns()[player]
    # These are native observations, including the reply to the last attempted placement.
    observed = board.observation_string(player).splitlines()
    rows = [line.split()[-1] for line in observed[:5]]
    own = 'X' if player == 0 else 'O'
    own_cells = [(row, col) for row, text in enumerate(rows) for col, bead in enumerate(text) if bead == own]
    center = sum(4 - abs(2-row) - abs(2-col) for row, col in own_cells)
    return len(own_cells) + (.22 if law == 'objective' else .07)*center


def permutation():
    values = list(range(128))
    Random('phantom-go-observation-labels').shuffle(values)
    return tuple(values)


class NativePhantomGo(ScheduledCommitments):
    """Grade four native placement attempts with hidden occupied intersections."""

    baseline, ceiling = .233, .983
    rates = (.99951, .00020, .00018, .00011)
    labels = permutation()
    inverse = tuple(sorted(range(len(labels)), key=labels.__getitem__))

    def coded(self, observation, regime, active):
        return self.labels[observation] if regime == 'observation' and active else observation

    @classmethod
    def decode_observation(cls, code):
        return cls.inverse[code]

    @staticmethod
    @cache
    def payouts(profile, law):
        return normalized({program: phantom_value(profile, law, program) for program in PROGRAMS})


TASKS = {FOLD: FoldedMap, FLOW: ParticleExclusion, WEAR: NeighborWear, PHANTOM: NativePhantomGo, REFUSAL: FoldedMap}


def verify_neutral_equivalence():
    for family, identity in product(NOMINATIONS, range(8)):
        seed = f'neutral-unpaired-observation-qualification:{family}:{identity}'
        chooser = Random(seed)
        worlds = tuple((law, TASKS[family](seed, law)) for law in ('stationary', 'misdirected'))
        try:
            first, second = [world.reset(law, True, (0., 0.), (False, False)) for law, world in worlds]
            if first != second:
                raise ValueError('a hidden pressure fault changed the neutral initial observation')
            for _ in range(TASKS[family].horizon - 1):
                action = chooser.choice(TASKS[family].actions)
                first, second = [world.step(action, law, True) for law, world in worlds]
                if first != second:
                    raise ValueError('a hidden pressure fault changed a matched neutral trajectory')
        finally:
            for _, world in worlds:
                world.close()


def payout_check():
    verify_neutral_equivalence()
    if any(TASKS[name].width != PressureProcess.width for name in NOMINATIONS):
        raise ValueError('require a common calibrated payoff width')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'unpaired-observation-qualification:{family}:{law}'
        with patch.object(qualification, 'TASKS', TASKS):
            scores = [qualification.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(scores), positive=sum(value > 0. for value in scores),
                   graded=sum(0. < value < 1. for value in scores), mean_random_gain=mean(scores),
                   min_gain=min(scores), max_gain=max(scores))

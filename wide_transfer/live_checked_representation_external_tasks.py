"""Irreversible sorbent packing and native hidden-connection decisions."""

from functools import cache
from itertools import product
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as qualification
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.live_checked_representation_external_dynamics import (
    FLOW, PHOTONS, ElectroosmoticCounterflow, PhotonCounterDeadTime, PublicReadout,
)
from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.panel import REGIMES
from wide_transfer.scope_monitor_tasks import KEEP


SORPTION = 'irreversible_sorbent_column_packing'
DARK_HEX = 'native_dark_hex_hidden_connections'
REFUSAL = 'electroosmotic_flow_without_verified_retreat'
NOMINATIONS = {FLOW: 'observation', PHOTONS: 'dynamics', SORPTION: 'objective', DARK_HEX: 'actions'}
STAGES = 4
MATERIALS = ((1.23, .24, .12), (.23, 1.32, .15), (.57, .56, .27))


@cache
def mixture(profile):
    rng = Random(f'sorbent-column-mixture:{profile}')
    return tuple((rng.uniform(.21, .94), rng.uniform(.22, .96), rng.uniform(.72, 1.28)) for _ in range(3))


def treatment(profile, layers, altered, objective):
    scores = []
    for first, second, current in mixture(profile):
        remaining = (first, second)
        head_loss = 0.
        previous = None
        for material, changed in zip(layers, altered, strict=True):
            affinity_a, affinity_b, resistance = MATERIALS[material]
            a, b = remaining
            contact = current * (.68 if changed else 1.)
            captured_a = a * affinity_a * contact / (1. + affinity_a*contact + .71*b)
            captured_b = b * affinity_b * contact / (1. + affinity_b*contact + .61*a)
            remaining = a-captured_a, b-captured_b
            head_loss += resistance * (.09 + .15*current) + .08*(previous == material)
            previous = material
            current /= 1. + resistance * (.24 + .35*(captured_a+captured_b))
        weights = (.38, 1.5) if objective else (1.36, .74)
        treated = weights[0]*(first-remaining[0]) + weights[1]*(second-remaining[1])
        scores.append(max(0., treated-head_loss))
    return mean(scores)


@cache
def column_bank(profile, law):
    altered = (law == 'dynamics',)*STAGES
    return {program: treatment(profile, program, altered, law == 'objective')
            for program in product(range(len(COMMANDS)), repeat=STAGES)}


class SorbentColumn(PublicReadout):
    """Lock layers in place before a delayed pulse exposes order-dependent treatment."""

    horizon, baseline, ceiling = 149, .229, .979
    rates = .99950, .00020, .00019, .00011
    scale, offset, modulus = 51, 107, 65537
    contexts, groups, marker = 9, 6, 100

    def initialize(self):
        self.events, self.programs, self.altered, self.credit = {}, {}, {}, 0.
        clock = 2
        for group in range(self.groups):
            profile = self.rng.randrange(self.contexts)
            grade = self.rng.uniform(.985, 1.)
            for stage in range(STAGES):
                clock += self.rng.randrange(1, 4)
                self.events[clock] = group, profile, stage, grade
            clock += self.rng.randrange(2, 6)

    def observe(self, regime, active):
        event = self.events.get(self.age)
        if event is None:
            return self.coded(0, regime, active)
        _, profile, stage, _ = event
        reading = profile + 1 if stage == 0 else self.marker + stage
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event is not None:
            group, profile, stage, grade = event
            choice = COMMANDS.index(command) if command in COMMANDS else None
            program = (*self.programs.get(group, ()), choice)
            altered = (*self.altered.get(group, ()), active and regime == 'dynamics')
            self.programs[group], self.altered[group] = program, altered
            if stage == STAGES - 1 and None not in program:
                law = regime if active else 'stationary'
                best = max(column_bank(profile, law).values())
                if best <= 0.:
                    raise ValueError('each column must admit a productive packing')
                self.credit += grade * min(1., treatment(profile, program, altered, law == 'objective') / best)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.groups

    @classmethod
    def remember(cls, reading, memory, command, _law):
        profile, previous, placed = memory if memory is not None else (None, 0, ())
        if 1 <= reading <= cls.contexts:
            return reading - 1, reading, ()
        if previous and command in COMMANDS:
            placed = (*placed, COMMANDS.index(command))
        return profile, reading, placed

    @classmethod
    def expert(cls, reading, memory, law):
        if not reading:
            return KEEP
        profile, _, placed = memory
        bank = column_bank(profile, law)
        best = max((program for program in bank if program[:len(placed)] == placed), key=bank.__getitem__)
        return COMMANDS[best[len(placed)]]


SIDE = 3
SQUARES = SIDE**2
BOARD_CODES = 3**SQUARES
POSITIONS = tuple(divmod(cell, SIDE) for cell in range(SQUARES))
PIECES = {'.': 0, 'x': 1, 'o': 2}
OPENINGS = 8


@cache
def native_hex():
    import pyspiel

    return pyspiel.load_game('dark_hex', {'board_size': SIDE, 'obstype': 'reveal-nothing'})


def dark_start(own, other):
    state = native_hex().new_initial_state()
    for placed, concealed in zip(own, other, strict=True):
        state.apply_action(placed)
        state.apply_action(concealed)
    return state


def board_code(state):
    code = 0
    for cell in state.observation_string(0).replace('\n', ''):
        code = 3*code + PIECES[cell]
    return code


def dark_candidates(state):
    origin = state.observation_string(0).replace('\n', '')
    anchors = [POSITIONS[cell] for cell, value in enumerate(origin) if value == 'x']

    def priority(cell):
        row, col = POSITIONS[cell]
        distance = min((abs(row-r) + abs(col-c) for r, c in anchors), default=0)
        return distance, abs(col-1), abs(row-1), cell

    return tuple(sorted(state.legal_actions(), key=priority)[:len(COMMANDS)])


def advance_dark(state, command, altered):
    candidates = dark_candidates(state)
    state.apply_action(candidates[min(command, len(candidates)-1)])
    while not state.is_terminal() and state.current_player() == 1:
        legal = state.legal_actions()
        ranked = sorted(legal, key=lambda cell: (abs(POSITIONS[cell][0]-1), abs(POSITIONS[cell][1]-1), cell))
        state.apply_action(ranked[(len(ranked)-1) if altered else min(1, len(ranked)-1)])


def native_value(state, turn, objective):
    if state.returns()[0] <= 0.:
        return 0.
    return max(.0, 1.-.012*max(0, turn-2)) if objective else 1.


def compatible_world(own, hidden, history, altered):
    state = dark_start(own, hidden)
    for reading, action in history:
        if state.is_terminal() or board_code(state) != reading:
            return None
        advance_dark(state, action, altered)
    return state


@cache
def dark_options(own, hidden_options, history, reading, altered, objective):
    worlds = [state for hidden in hidden_options
              if (state := compatible_world(own, hidden, history, altered)) is not None
              and not state.is_terminal() and board_code(state) == reading]
    if not worlds:
        raise ValueError('the public history rules out every registered native opening')
    options = []
    for command in range(len(dark_candidates(worlds[0]))):
        score = 0.
        following = {}
        for possible in worlds:
            state = possible.clone()
            advance_dark(state, command, altered)
            if state.is_terminal():
                score += native_value(state, len(history)+1, objective)
            else:
                signature = board_code(state)
                following[signature] = following.get(signature, 0) + 1
        path = (*history, (reading, command))
        for signature, count in following.items():
            score += count * max(dark_options(own, hidden_options, path, signature, altered, objective))
        options.append(score / len(worlds))
    return tuple(options)


@cache
def native_catalogue():
    """Use the first public openings with a winning alternative in both fixed opponent laws."""
    chosen = []
    rng = Random('checked-representation-dark-hex-openings')
    for _ in range(480):
        first, second, unseen, a, b = rng.sample(range(SQUARES), 5)
        own = first, second
        hidden = (unseen, a), (unseen, b)
        pair = own, hidden
        if pair in chosen:
            continue
        reading = board_code(dark_start(own, hidden[0]))
        normal = dark_options(own, hidden, (), reading, False, False)
        altered = dark_options(own, hidden, (), reading, True, False)
        goal = dark_options(own, hidden, (), reading, False, True)
        if (min(max(normal), max(altered)) == 1. and max(goal) >= .98
                and (min(normal) < 1. or min(altered) < 1.)):
            chosen.append(pair)
            if len(chosen) == OPENINGS:
                return tuple(chosen)
    raise ValueError('the deterministic opening catalogue needs eight distinct and nonconstant public choices')


class NativeDarkHex(PublicReadout):
    """Execute native hidden placements, legal retries and connection payoffs."""

    horizon, baseline, ceiling = 139, .238, .988
    rates = .99950, .00020, .00018, .00012
    scale, offset, modulus = 103, 2701, 1 << 20
    rounds, scramble = 5, 390737

    def initialize(self):
        self.events, self.courses, self.turns, self.credit = {}, [], [], 0.
        openings = native_catalogue()
        clock = 2
        for slot in range(self.rounds):
            profile = self.rng.randrange(len(openings))
            own, hidden_options = openings[profile]
            game = dark_start(own, self.rng.choice(hidden_options))
            self.courses.append((profile, game, self.rng.uniform(.984, 1.)))
            self.turns.append(0)
            for _ in range(7):
                clock += self.rng.randrange(1, 4)
                self.events[clock] = slot
            clock += self.rng.randrange(2, 6)

    def coded(self, word, regime, active):
        return super().coded(word ^ self.scramble if active and regime == 'observation' else word, regime, active)

    @classmethod
    def decode_observation(cls, code):
        return super().decode_observation(code) ^ cls.scramble

    def observe(self, regime, active):
        slot = self.events.get(self.age)
        reading = 0
        if slot is not None:
            profile, game, _ = self.courses[slot]
            if game is not None and not game.is_terminal():
                reading = 1 + (slot*OPENINGS + profile)*BOARD_CODES + board_code(game)
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        slot = self.events.get(self.age)
        if slot is not None:
            profile, game, grade = self.courses[slot]
            if game is not None and not game.is_terminal():
                if command in COMMANDS:
                    self.turns[slot] += 1
                    advance_dark(game, COMMANDS.index(command), active and regime == 'dynamics')
                    if game.is_terminal():
                        self.credit += grade * native_value(game, self.turns[slot], active and regime == 'objective')
                else:
                    self.courses[slot] = profile, None, grade
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / self.rounds

    @classmethod
    def remember(cls, reading, memory, command, _law):
        slot, previous, history = memory if memory is not None else (-1, None, ())
        if previous is not None and command in COMMANDS:
            history = (*history, (previous, COMMANDS.index(command)))
        if not reading:
            return slot, None, history
        packed, board = divmod(reading-1, BOARD_CODES)
        current, _ = divmod(packed, OPENINGS)
        return current, board, history if current == slot else ()

    @classmethod
    def expert(cls, reading, memory, law):
        if not reading:
            return KEEP
        packed, board = divmod(reading-1, BOARD_CODES)
        _, profile = divmod(packed, OPENINGS)
        own, hidden = native_catalogue()[profile]
        _, _, history = memory
        options = dark_options(own, hidden, history, board, law == 'dynamics', law == 'objective')
        return COMMANDS[max(range(len(options)), key=options.__getitem__)]


TASKS = {FLOW: ElectroosmoticCounterflow, PHOTONS: PhotonCounterDeadTime, SORPTION: SorbentColumn,
         DARK_HEX: NativeDarkHex, REFUSAL: ElectroosmoticCounterflow}


def verify_neutral_equivalence():
    for family, identity in product(NOMINATIONS, range(8)):
        seed = f'checked-representation-neutral-qualification:{family}:{identity}'
        actor = Random(seed)
        worlds = tuple((law, TASKS[family](seed, law)) for law in ('stationary', 'misdirected'))
        try:
            a, b = (world.reset(law, True, (0., 0.), (False, False)) for law, world in worlds)
            if a != b:
                raise ValueError(f'{family} changed the neutral initial report')
            for _ in range(TASKS[family].horizon-1):
                command = actor.choice(TASKS[family].actions)
                a, b = (world.step(command, law, True) for law, world in worlds)
                if a != b:
                    raise ValueError(f'{family} changed a matched neutral trajectory')
        finally:
            for _, world in worlds:
                world.close()


def payout_check():
    verify_neutral_equivalence()
    if any(TASKS[family].width != PressureProcess.width for family in NOMINATIONS):
        raise ValueError('the headroom comparison requires the common calibrated payoff width')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'checked-representation-payout-qualification:{family}:{law}'
        with patch.object(qualification, 'TASKS', TASKS):
            values = [qualification.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(values), positive=sum(value > 0. for value in values),
                   graded=sum(0. < value < 1. for value in values), mean_random_gain=mean(values),
                   min_gain=min(values), max_gain=max(values))

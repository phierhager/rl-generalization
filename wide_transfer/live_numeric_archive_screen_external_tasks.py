"""Fresh observation-repair settings with thermofluid, threshold and irreversible dynamics."""

from functools import cache
from itertools import product
from random import Random
from statistics import mean
from unittest.mock import patch

from wide_transfer import live_action_memory_external_tasks as qualification
from wide_transfer.lease_retention_tasks import PressureProcess
from wide_transfer.live_numeric_archive_screen_external_dynamics import PIPE, PULSE, CapillaryHeatPipe, ThresholdNetwork
from wide_transfer.live_ordinary_readout_credit_external_tasks import COMMANDS
from wide_transfer.panel import REGIMES
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


SPILL = 'irreversible_register_spill_allocation'
BRIDGE = 'native_bridge_uncontested_contract_bidding'
REFUSAL = 'capillary_heat_pipe_without_verified_retreat'
NOMINATIONS = {name: 'observation' for name in (PIPE, PULSE, SPILL, BRIDGE)}
PREFIX_STRIDE = 4096
BRIDGE_DEALS = 1, 2, 3, 4, 6, 7, 8, 9, 12, 15, 16, 18


def prefix_word(actions):
    number = 1
    for action in actions:
        number = number*4 + action
    return number


def prefix_from_word(number):
    moves = []
    while number >= 4:
        number, command = divmod(number, 4)
        moves.append(command)
    if number != 1:
        raise ValueError('a visible prefix must start with its sentinel')
    return tuple(reversed(moves))


class PublicOpportunities(DelayedChallenge):
    """Expose public contexts and irreversible choices at irregular commitment times."""

    profile_count, lots, modulus = 12, 5, 262_144
    scale, offset, scramble = 271, 9531, 16825

    def initialize(self):
        self.events, self.selected, self.active_dynamics, self.credit = {}, {}, {}, 0.
        clock = 2
        for lot in range(self.lots):
            profile = self.rng.randrange(self.profile_count)
            grade = self.rng.uniform(.984, 1.)
            length = self.length(profile)
            for position in range(length):
                clock += self.rng.randrange(1, 4)
                self.events[clock] = lot, profile, position, length, grade
            clock += self.rng.randrange(2, 6)

    def coded(self, word, regime, active):
        return ((word ^ self.scramble)*self.scale + self.offset) % self.modulus if active and regime == 'observation' else word

    @classmethod
    def decode_observation(cls, code):
        return ((code-cls.offset)*pow(cls.scale, -1, cls.modulus) % cls.modulus) ^ cls.scramble

    def observe(self, regime, active):
        event = self.events.get(self.age)
        if event is None:
            return self.coded(0, regime, active)
        lot, profile, _, _, _ = event
        word = 1 + profile*PREFIX_STRIDE + prefix_word(self.selected.get(lot, ()))
        return self.coded(word, regime, active)

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event is not None:
            lot, profile, position, length, grade = event
            history = (*self.selected.get(lot, ()), COMMANDS.index(command) if command in COMMANDS else 3)
            dynamics = (*self.active_dynamics.get(lot, ()), active and regime == 'dynamics')
            self.selected[lot], self.active_dynamics[lot] = history, dynamics
            if position + 1 == length:
                law = regime if active else 'stationary'
                self.credit += grade*self.payoff(profile, history, dynamics, law)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit/self.lots

    @classmethod
    def expert(cls, word, _memory, law):
        if word == 0:
            return KEEP
        profile, prefix = divmod(word-1, PREFIX_STRIDE)
        moves = prefix_from_word(prefix)
        best = cls.best(profile, moves, law)
        return KEEP if best is None else COMMANDS[best]


@cache
def register_workload(profile):
    random = Random(f'archive-screen-register-workload:{profile}')
    count = 4 + profile % 3
    return tuple((min(count+1, start + random.randrange(2, 5)), random.randrange(2, 8), bool(random.getrandbits(1)))
                 for start in range(count))


def register_score(profile, program, changed, objective):
    """A written register evicts live ranges and can leave a late dependency unfulfilled."""
    workload = register_workload(profile)
    live, retired = {}, set()
    for index, (chosen, disruption) in enumerate(zip(program, changed, strict=True)):
        expired = [item for item in live if workload[item][0] <= index]
        retired.update(expired)
        for item in expired:
            del live[item]
        if chosen >= len(COMMANDS):
            continue
        occupied = {chosen}
        if disruption and workload[index][2]:
            occupied.add((chosen + 1) % len(COMMANDS))
        live = {item: location for item, location in live.items() if location not in occupied}
        live[index] = chosen
    retired.update(live)
    units = sum(workload[index][1] for index in retired)
    dependency = {0, 2, len(workload)-1} if objective else {1, len(workload)-1}
    required = 3 if not objective else 6
    return units + (required if dependency <= retired else 0)


@cache
def register_bank(profile, law):
    length = len(register_workload(profile))
    altered = (law == 'dynamics',)*length
    return {program: register_score(profile, program, altered, law == 'objective')
            for program in product(range(len(COMMANDS)), repeat=length)}


@cache
def register_oracle(profile, law):
    return max(register_bank(profile, law).values())


class IrreversibleRegisterSpills(PublicOpportunities):
    horizon, baseline, ceiling = 151, .231, .981
    rates = .99950, .00019, .00020, .00011

    @staticmethod
    def length(profile):
        return len(register_workload(profile))

    @staticmethod
    def payoff(profile, program, altered, law):
        best = register_oracle(profile, law)
        return min(1., register_score(profile, program, altered, law == 'objective')/best)

    @staticmethod
    def best(profile, prefix, law):
        bank = register_bank(profile, law)
        candidates = (program for program in bank if program[:len(prefix)] == prefix)
        plan = max(candidates, key=bank.__getitem__, default=None)
        return None if plan is None or len(prefix) == len(plan) else plan[len(prefix)]


def dealer_seed(profile):
    return 721001 + 3571*profile


def bridge_auction(profile):
    import pyspiel

    game = pyspiel.load_game('bridge_uncontested_bidding', {'rng_seed': dealer_seed(profile), 'num_redeals': 1})
    state = game.new_initial_state()
    state.apply_action(state.chance_outcomes()[0][0])
    return state


def native_bid(state, command, position):
    legal = state.legal_actions()
    bids = legal[1:]
    if not bids or position and command == 0:
        return legal[0]
    if position == 0:
        return bids[min((0, 2, 4)[command], len(bids)-1)]
    return bids[min((0, 0, 4)[command], len(bids)-1)]


def partner_bid(state, changed):
    legal = state.legal_actions()
    if len(legal) <= 1:
        return legal[0]
    hand = state.information_state_string(state.current_player()).split(' ', 1)[0]
    shape = max(map(len, hand.split('.')))
    if shape < (5 if changed else 4):
        return legal[0]
    return legal[min(1 + 3*int(changed), len(legal)-1)]


@cache
def bridge_score(profile, program, changed):
    state = bridge_auction(profile)
    highest = 0
    for position, (command, altered) in enumerate(zip(program, changed, strict=True)):
        if state.is_terminal():
            break
        if state.current_player() != 0:
            raise ValueError('one native partner response must follow each controlled call')
        action = native_bid(state, command, position)
        state.apply_action(action)
        highest = max(highest, action)
        if not state.is_terminal():
            response = partner_bid(state, altered)
            state.apply_action(response)
            highest = max(highest, response)
    for _ in range(3):
        if state.is_terminal():
            return state.returns()[0], highest
        state.apply_action(state.legal_actions()[0])
    raise ValueError('a bounded native auction must close after the final passes')


def bridge_value(profile, program, altered, law):
    score, bid = bridge_score(profile, program, altered)
    if law == 'objective':
        contract_level = (bid+4)//5
        return score - 45.*contract_level + 35.*(bid > 0 and bid % 5 == 0)
    return score


@cache
def bridge_bank(profile, law):
    length = 2 + profile % 2
    altered = (law == 'dynamics',)*length
    return {program: bridge_value(profile, program, altered, law)
            for program in product(range(len(COMMANDS)), repeat=length)}


@cache
def bridge_range(profile, law):
    values = bridge_bank(profile, law).values()
    return min(values), max(values)


class NativeBridgeAuction(PublicOpportunities):
    """Score actual native duplicate contracts from variable sequences of public calls."""

    horizon, baseline, ceiling = 129, .234, .984
    lots, scale, offset, scramble = 7, 193, 7229, 9337
    rates = .99950, .00020, .00018, .00012

    @staticmethod
    def length(profile):
        return 2 + BRIDGE_DEALS[profile] % 2

    @staticmethod
    def payoff(profile, program, altered, law):
        if any(command >= len(COMMANDS) for command in program):
            return 0.
        deal = BRIDGE_DEALS[profile]
        low, high = bridge_range(deal, law)
        if high <= low:
            raise ValueError('each registered native deal needs distinct achievable payoffs')
        value = bridge_value(deal, program, altered, law)
        return min(1., max(0., (value-low)/(high-low)))

    @staticmethod
    def best(profile, prefix, law):
        bank = bridge_bank(BRIDGE_DEALS[profile], law)
        candidates = (program for program in bank if program[:len(prefix)] == prefix)
        plan = max(candidates, key=bank.__getitem__, default=None)
        return None if plan is None or len(prefix) == len(plan) else plan[len(prefix)]


TASKS = {PIPE: CapillaryHeatPipe, PULSE: ThresholdNetwork, SPILL: IrreversibleRegisterSpills,
         BRIDGE: NativeBridgeAuction, REFUSAL: CapillaryHeatPipe}


def verify_neutral_equivalence():
    for family, identity in product(NOMINATIONS, range(8)):
        seed = f'archive-screen-neutral-qualification:{family}:{identity}'
        actor = Random(seed)
        worlds = tuple((law, TASKS[family](seed, law)) for law in ('stationary', 'misdirected'))
        try:
            first, second = [world.reset(law, True, (0., 0.), (False, False)) for law, world in worlds]
            if first != second:
                raise ValueError('the hidden pressure fault changed a neutral initial observation')
            for _ in range(TASKS[family].horizon - 1):
                command = actor.choice(TASKS[family].actions)
                first, second = [world.step(command, law, True) for law, world in worlds]
                if first != second:
                    raise ValueError('the hidden pressure fault changed a matched neutral trajectory')
        finally:
            for _, world in worlds:
                world.close()


def payout_check():
    verify_neutral_equivalence()
    if any(TASKS[name].width != PressureProcess.width for name in NOMINATIONS):
        raise ValueError('require a common calibrated payoff width')
    for family, law in product(NOMINATIONS, REGIMES):
        seed = f'archive-screen-payout-qualification:{family}:{law}'
        with patch.object(qualification, 'TASKS', TASKS):
            returns = [qualification.payout(family, law, f'{seed}:{draw}') for draw in range(32)]
        yield dict(family=family, law=law, draws=len(returns), positive=sum(value > 0. for value in returns),
                   graded=sum(0. < value < 1. for value in returns), mean_random_gain=mean(returns),
                   min_gain=min(returns), max_gain=max(returns))

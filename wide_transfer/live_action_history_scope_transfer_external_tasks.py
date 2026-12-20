"""Fresh continuous, partially observed, irreversible and native decision mechanisms."""

from functools import cache
from math import exp
from random import Random

from wide_transfer.live_checked_representation_external_dynamics import PublicReadout, clip, quantize
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


REACTOR = 'nonlinear_reagent_competition_control'
BUFFERS = 'censored_noncommuting_buffer_control'
BUNDLES = 'irreversible_multi_quota_procurement'
BLACKJACK = 'native_blackjack_clipped_risk_control'
REFUSAL = 'reagent_competition_without_attested_retreat'
COMMANDS = SECURE, FAST, REVERSE
NOMINATIONS = {REACTOR: 'dynamics', BUFFERS: 'observation', BUNDLES: 'objective', BLACKJACK: 'actions'}


class ReagentCompetition(PublicReadout):
    """Regulate two competing reactions that consume a shared, fluctuating reagent."""

    horizon, baseline, ceiling = 145, .228, .978
    rates = .99951, .00020, .00018, .00011
    scale, offset, modulus = 173, 643, 131071
    bins = 13, 13, 11
    inflows = ((.22, .02, .04), (.075, .075, .20), (.02, .22, .04))
    targets = ((.72, .24), (.47, .48), (.25, .73))

    def initialize(self):
        self.state = tuple(self.rng.uniform(.23, .63) for _ in self.bins)
        self.credit = 0.
        self.inputs = []
        goal = self.rng.randrange(len(self.targets))
        for _ in range(self.horizon):
            if self.rng.random() < .19:
                goal = self.rng.randrange(len(self.targets))
            self.inputs.append((goal, tuple(self.rng.uniform(-.015, .015) for _ in self.bins),
                                self.rng.uniform(.988, 1.)))

    @staticmethod
    def transition(state, feed, law):
        a, b, reserve = state
        left, right, replenished = feed
        competition = (.29 if law == 'dynamics' else .17) * a * b
        converted_a, converted_b = .22 * a * reserve, .27 * b * reserve
        return (clip(.73 * a + converted_a - competition + left),
                clip(.72 * b + converted_b - competition + right),
                clip(.81 * reserve + .05 + replenished - converted_a - converted_b))

    @classmethod
    def costs(cls, state, goal, law):
        target = cls.targets[(goal + (law == 'objective')) % len(cls.targets)]
        costs = []
        for feed in cls.inflows:
            first = cls.transition(state, feed, law)
            a, b, reserve = cls.transition(first, (.04, .04, .07), law)
            costs.append((a - target[0]) ** 2 + (b - target[1]) ** 2 + .28 * (.48 - reserve) ** 2)
        return costs

    def observe(self, regime, active):
        code = self.inputs[self.age][0]
        for value, width in zip(self.state, self.bins, strict=True):
            code = code * width + quantize(value, width)
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        goal, shocks, grade = self.inputs[self.age]
        feed = (.04, .04, .07)
        if command in COMMANDS:
            index = COMMANDS.index(command)
            costs = self.costs(self.state, goal, law)
            self.credit += grade * exp(-2. * (costs[index] - min(costs)))
            feed = self.inflows[index]
        self.state = tuple(clip(value + shock) for value, shock in zip(self.transition(self.state, feed, law), shocks))
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def expert(cls, reading, _memory, law):
        state = []
        for width in reversed(cls.bins):
            reading, digit = divmod(reading, width)
            state.append(digit / (width - 1))
        costs = cls.costs(tuple(reversed(state)), reading, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


class CensoredBuffers(PublicReadout):
    """Infer ordered queue loads through public arrivals, directed service and buffer swaps."""

    horizon, baseline, ceiling = 139, .233, .983
    rates = .99952, .00017, .00021, .00010
    scale, offset, modulus = 127, 1879, 65537
    bins, hidden = 7, 7 * 7

    def initialize(self):
        self.loads = self.rng.randrange(self.bins), self.rng.randrange(self.bins)
        self.credit = 0.
        self.inputs = []
        target = self.rng.randrange(2)
        for age in range(self.horizon):
            if self.rng.random() < .27:
                target = self.rng.randrange(2)
            self.inputs.append((self.rng.randrange(3), target, not age or self.rng.random() < .23,
                                self.rng.uniform(.986, 1.)))

    @classmethod
    def transition(cls, loads, arrival, command, law):
        left, right = loads
        if command == SECURE:
            left = max(0, left - (1 if law == 'dynamics' else 2))
        elif command == REVERSE:
            right = max(0, right - (3 if law == 'dynamics' else 2))
        elif command == FAST:
            left, right = right, left
        return min(cls.bins - 1, left + (arrival == 0)), min(cls.bins - 1, right + (arrival == 2))

    @classmethod
    def costs(cls, loads, arrival, target, law):
        goal = target ^ (law == 'objective')
        values = []
        for action in COMMANDS:
            remaining = cls.transition(loads, arrival, action, law)
            values.append(.16 * remaining[goal] ** 2 + .045 * remaining[1 - goal] ** 2 + .035 * (action == FAST))
        return values

    def observe(self, regime, active):
        arrival, target, reveal, _ = self.inputs[self.age]
        categorical = self.loads[0] * self.bins + self.loads[1]
        if not reveal and active and regime == 'observation':
            categorical = self.hidden + sum(self.loads)
        return self.coded((2 * arrival + target) * (self.hidden + 2 * self.bins - 1) + categorical, regime, active)

    def update(self, command, regime, active):
        law = regime if active else 'stationary'
        arrival, target, _, grade = self.inputs[self.age]
        if command in COMMANDS:
            costs = self.costs(self.loads, arrival, target, law)
            self.credit += grade * exp(-.53 * (costs[COMMANDS.index(command)] - min(costs)))
        self.loads = self.transition(self.loads, arrival, command, law)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.credit / (self.horizon - 1)

    @classmethod
    def remember(cls, reading, previous, command, law):
        factors, masked = divmod(reading, cls.hidden + 2 * cls.bins - 1)
        loads = (divmod(masked, cls.bins) if masked < cls.hidden
                 else cls.transition(previous[0], previous[1], command, law))
        return loads, factors // 2

    @classmethod
    def expert(cls, reading, memory, law):
        loads, arrival = memory
        target = reading // (cls.hidden + 2 * cls.bins - 1) % 2
        costs = cls.costs(loads, arrival, target, law)
        return COMMANDS[min(range(len(costs)), key=costs.__getitem__)]


SLOTS, LOTS, SUPPLIES, BUDGET = 5, 5, 3, 4


def offer(profile, slot, action, law):
    """Return the token charge and three component quantities of a committed offer."""
    first = (profile + slot + action) % SUPPLIES
    second = (first + 1 + (slot + profile + (law == 'dynamics')) % 2) % SUPPLIES
    charge = 2 if (slot + action) % 3 == 1 else 1
    supplies = tuple(int(axis == first) + int(charge == 2 and axis == second) for axis in range(SUPPLIES))
    return charge, supplies


def fulfill(stock, profile, law):
    required = (profile + (law == 'objective')) % SUPPLIES
    return float(all(count >= 1 + (index == required) for index, count in enumerate(stock)))


def procure(stock, remaining, profile, slot, action, law):
    charge, quantities = offer(profile, slot, action, law)
    if charge > remaining:
        return stock, remaining
    return tuple(min(2, level + add) for level, add in zip(stock, quantities, strict=True)), remaining - charge


@cache
def procurement_values(stock, remaining, profile, slot, law):
    if slot == SLOTS:
        return fulfill(stock, profile, law)
    next_states = [(stock, remaining)]
    next_states.extend(procure(stock, remaining, profile, slot, action, law) for action in range(len(COMMANDS)))
    return max(procurement_values(new, resources, profile, slot + 1, law) for new, resources in next_states)


class QuotaProcurement(PublicReadout):
    """Purchase nonrefundable bundles against a terminal multi-resource completion test."""

    horizon, baseline, ceiling = 151, .236, .986
    rates = .99948, .00019, .00020, .00013
    scale, offset, modulus = 113, 4349, 500009

    def initialize(self):
        self.profiles = tuple(self.rng.randrange(6) for _ in range(LOTS))
        self.grades = tuple(self.rng.uniform(.985, 1.) for _ in range(LOTS))
        self.orders = [(0,) * SUPPLIES for _ in range(LOTS)]
        self.remaining = [BUDGET] * LOTS
        self.events = {}
        age = 3
        for lot in range(LOTS):
            for slot in range(SLOTS):
                age += self.rng.randrange(2, 5)
                self.events[age] = lot, slot
            age += self.rng.randrange(2, 6)

    def observe(self, regime, active):
        event = self.events.get(self.age)
        code = 0
        if event is not None:
            lot, slot = event
            code = (self.profiles[lot] * SLOTS + slot) * (BUDGET + 1) + self.remaining[lot]
            for quantity in self.orders[lot]:
                code = 3 * code + quantity
            code += 1
        return self.coded(code, regime, active)

    def update(self, command, regime, active):
        event = self.events.get(self.age)
        if event is not None and command in COMMANDS:
            lot, slot = event
            law = regime if active else 'stationary'
            self.orders[lot], self.remaining[lot] = procure(self.orders[lot], self.remaining[lot], self.profiles[lot],
                                                            slot, COMMANDS.index(command), law)
        self.fault(command)

    def quality(self, regime, active):
        law = regime if active else 'stationary'
        return sum(grade * fulfill(stock, profile, law) for stock, profile, grade in
                   zip(self.orders, self.profiles, self.grades, strict=True)) / LOTS

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == 0:
            return KEEP
        code, stock = reading - 1, []
        for _ in range(SUPPLIES):
            code, level = divmod(code, 3)
            stock.append(level)
        stock = tuple(reversed(stock))
        profile_slot, remaining = divmod(code, BUDGET + 1)
        profile, slot = divmod(profile_slot, SLOTS)
        choices = [procurement_values(stock, remaining, profile, slot + 1, law)]
        for action in range(len(COMMANDS)):
            new, resources = procure(stock, remaining, profile, slot, action, law)
            choices.append(procurement_values(new, resources, profile, slot + 1, law))
        return (KEEP, *COMMANDS)[max(range(len(choices)), key=choices.__getitem__)]


@cache
def blackjack():
    import pyspiel

    return pyspiel.load_game('blackjack')


def card_value(card):
    rank = card[1:]
    if rank == 'A':
        return 1
    return min(10, int(rank)) if rank.isdigit() else 10


def usable_total(hard, ace):
    return hard + 10 if ace and hard <= 11 else hard


def rank_weights(law):
    masses = (1.,) * 9 + ((6.2 if law == 'dynamics' else 4.),)
    return tuple(value / sum(masses) for value in masses)


@cache
def dealer(hard, ace, law):
    total = usable_total(hard, ace)
    if total >= 17:
        return tuple(float(outcome == min(22, total)) for outcome in range(17, 23))
    results = [dealer(hard + rank, ace or rank == 1, law) for rank in range(1, 11)]
    weights = rank_weights(law)
    return tuple(sum(weight * options[index] for weight, options in zip(weights, results, strict=True))
                 for index in range(6))


@cache
def card_values(hard, ace, upcard, law):
    total = usable_total(hard, ace)
    if total > 21:
        penalty = -1.65 if law == 'objective' else -1.
        return penalty, penalty
    probabilities = dealer(upcard, upcard == 1, law)
    stand = sum(chance * (1. if target > 21 or total > target else -1. if total < target else 0.)
                for target, chance in zip(range(17, 23), probabilities, strict=True))
    hit = sum(weight * max(card_values(hard + rank, ace or rank == 1, upcard, law))
              for rank, weight in enumerate(rank_weights(law), 1))
    return hit, stand


class NativeBlackjack(PublicReadout):
    """Make sequential native hit or stand decisions on fresh uncertain hands."""

    hands, window = 12, 9
    horizon, baseline, ceiling = hands * window + 1, .231, .981
    rates = .99950, .00018, .00021, .00011
    scale, offset, modulus = 157, 2731, 65537

    def initialize(self):
        self.states = [None] * self.hands
        self.measurements = [[] for _ in range(self.hands)]
        self.won = [False] * self.hands
        self.seeds = [Random(self.rng.getrandbits(64)) for _ in range(self.hands)]
        self.grades = [self.rng.uniform(.989, 1.) for _ in range(self.hands)]

    def chance(self, state, hand, law):
        while state.is_chance_node():
            outcomes = state.chance_outcomes()
            actions, weights = zip(*outcomes, strict=True)
            if law == 'dynamics':
                weights = [weight * (1.55 if action % 13 >= 9 else 1.)
                           for action, weight in zip(actions, weights, strict=True)]
            state.apply_action(self.seeds[hand].choices(actions, weights=weights)[0])

    def current(self, regime, active):
        hand = min(self.age // self.window, self.hands - 1)
        if self.states[hand] is None:
            state = self.states[hand] = blackjack().new_initial_state()
            self.chance(state, hand, regime if active else 'stationary')
        return hand, self.states[hand]

    @staticmethod
    def hand_fields(state):
        lines = state.observation_string(0).splitlines()
        cards = [card_value(card) for card in lines[2].split('Cards: ', 1)[1].split()]
        upcard = card_value(lines[3].split('Cards: ', 1)[1].split()[-1])
        return sum(cards), 1 in cards, upcard

    def observe(self, regime, active):
        _, state = self.current(regime, active)
        if state.is_terminal():
            return self.coded(0, regime, active)
        hard, ace, upcard = self.hand_fields(state)
        total = usable_total(hard, ace)
        return self.coded(1 + (upcard - 1) * 44 + 2 * total + int(total != hard), regime, active)

    def update(self, command, regime, active):
        hand, state = self.current(regime, active)
        law = regime if active else 'stationary'
        if not state.is_terminal():
            action = 0 if command == SECURE else 1
            credit = 0.
            if command in COMMANDS:
                values = card_values(*self.hand_fields(state), law)
                credit = self.grades[hand] * exp(-2.4 * (max(values) - values[action]))
            self.measurements[hand].append(credit)
            state.apply_action(action)
            self.chance(state, hand, law)
            self.won[hand] = state.is_terminal() and state.returns()[0] > 0.
        self.fault(command)

    def quality(self, _regime, _active):
        outcomes = [sum(credits) / len(credits) * (.99 + .01 * win)
                    for credits, win in zip(self.measurements, self.won, strict=True) if credits]
        return sum(outcomes) / len(outcomes) if outcomes else 0.

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading == 0:
            return KEEP
        upcard, pair = divmod(reading - 1, 44)
        total, soft = divmod(pair, 2)
        hit, stand = card_values(total - 10 * soft, bool(soft), upcard + 1, law)
        return SECURE if hit > stand else REVERSE


TASKS = {REACTOR: ReagentCompetition, BUFFERS: CensoredBuffers, BUNDLES: QuotaProcurement,
         BLACKJACK: NativeBlackjack, REFUSAL: ReagentCompetition}

"""Earlier sealed learners face native Snake, a capstan, joint sensing and cutting stock."""

from functools import cache
from math import copysign, exp, pi, sin, tanh
from random import Random

from wide_transfer.evidence_priority_transfer_external_tasks import COMMANDS, IrrevocableOffers
from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import KEEP


NATIVE = 'native_snake_trail_commitment'
CAPSTAN = 'continuous_slipping_capstan_drive'
SENSORS = 'stochastic_crossed_flow_inspection'
CUTTING = 'irreversible_kerf_cutting_stock'
REFUSAL = 'cutting_stock_without_verified_retreat'
NOMINATIONS = {NATIVE: 'objective', CAPSTAN: 'dynamics', SENSORS: 'observation', CUTTING: 'actions'}


@cache
def snake_game():
    import pyspiel

    return pyspiel.load_game('snake', {'horizon': 18, 'rows': 8, 'columns': 8, 'players': 2})


@cache
def snake_state(events):
    if not events:
        return snake_game().new_initial_state()
    parent = snake_state(events[:-1])
    move = events[-1]
    if isinstance(move, int):
        return parent.child(move)
    state = parent.clone()
    state.apply_actions(list(move))
    return state


def snake_chance(events, rng):
    for _ in range(8):
        state = snake_state(events)
        if not state.is_chance_node():
            return events
        candidates, weights = zip(*state.chance_outcomes(), strict=True)
        events = (*events, rng.choices(candidates, weights, k=1)[0])
    raise ValueError('the native board needs a simultaneous action or a terminal state')


@cache
def snake_board(events):
    cells = str(snake_state(events)).splitlines()[:8]
    return {token: tuple((row, col) for row, line in enumerate(cells) for col, body in enumerate(line)
                         if body == token) for token in ('0', '1', '*')}


ANGLES = ((-1, 0), (0, 1), (1, 0), (0, -1))


class TrailSnake(IrrevocableOffers):
    """Choose headings under native simultaneous motion, blocked cells and respawns."""

    horizon, baseline, ceiling = 112, .226, .976
    offers = (7, 21, 40, 56, 73, 91)
    rates, scale, offset, modulus = (.99951, .00017, .00018, .00014), 179, 16987, 2147483647

    def initialize(self):
        super().initialize()
        pacing = self.rng.randrange(2)
        self.offers = tuple(age + pacing * (index + 1) + self.rng.randrange(3)
                            for index, age in enumerate(type(self).offers))

    @staticmethod
    @cache
    def initial(profile):
        return snake_chance((), Random(f'native-snake-public-apples:{profile}'))

    @staticmethod
    def transition(profile, step, events, action, altered):
        state = snake_state(events)
        if state.is_terminal():
            return events
        legal = state.legal_actions(0)
        chosen = legal[(action + step + profile) % len(legal)]
        rng = Random(f'native-snake-pursuit-and-spawns:{profile}:{step}')
        opposing = state.legal_actions(1)
        grid = snake_board(events)
        if altered and grid['1'] and grid['*']:
            row, col = grid['1'][0]
            opposing = sorted(opposing, key=lambda direct: (
                min(abs(row + ANGLES[direct][0] - i) + abs(col + ANGLES[direct][1] - j) for i, j in grid['*']), direct))
            action_1 = opposing[0]
        else:
            action_1 = rng.choice(opposing)
        return snake_chance((*events, (chosen, action_1)), rng)

    @staticmethod
    def terminal(profile, events, alternate):
        native = snake_state(events).returns()
        grid = snake_board(events)
        ours = grid['0']
        if not ours:
            return 10 * native[0] - 8 - 3 * native[1]
        if alternate:
            target = (2 + profile % 3, 2 + profile // 3)
            return 5 * native[0] - min(abs(i - target[0]) + abs(j - target[1]) for i, j in ours) ** 2
        targets = grid['*'] or ((3, 3),)
        return 12 * native[0] - 3 * native[1] - min(abs(i - a) + abs(j - b) for i, j in ours for a, b in targets)

    def telemetry(self, events, altered):
        board = snake_board(events)
        return min(self.telemetry_size - 1, len(board['0']) * 2 + (0 if altered else len(board['1'])))


class SlippingCapstan(IrrevocableOffers):
    """Transfer cable travel through slip, changing wrap and a retained heat state."""

    horizon, baseline, ceiling = 115, .224, .974
    offers = (9, 25, 42, 57, 75, 101)
    rates, scale, offset, modulus = (.99949, .00019, .00019, .00013), 181, 1193, 2147483647

    @staticmethod
    def initial(profile):
        return .1 * (profile % 4 - 1.5), 0., 0., .21 + .015 * profile, .1

    @staticmethod
    def transition(profile, step, state, action, altered):
        cable, rotor, velocity, tension, heat = state
        drive = (-.48, .53, .10)[action]
        friction = (.31 if altered else .44) - .15 * tanh(heat)
        for tick in range((8, 5, 9, 7, 6, 10)[step]):
            wrap = pi * (.59 + .17 * sin(2 * cable + .11 * profile))
            traction = tension * (exp(friction * wrap) - 1.)
            rotor += .14 * (drive - .24 * rotor)
            slip = rotor - velocity
            transmitted = copysign(min(1.7 * abs(slip), traction), slip)
            load = .028 * sin(.7 * profile + .4 * step + .12 * tick)
            velocity += .19 * (transmitted - .21 * velocity - .17 * tension + load)
            cable += .14 * velocity
            tension = .84 * tension + .16 * (.31 + .14 * tanh(cable + velocity))
            heat = .92 * heat + .095 * abs(slip * transmitted) + .028 * drive ** 2
        return cable, rotor, velocity, tension, heat

    @staticmethod
    def terminal(profile, state, alternate):
        cable, rotor, velocity, tension, heat = state
        desired = (-.54 if alternate else .49) + .034 * (profile % 4 - 1)
        return -abs(cable - desired) - .18 * abs(velocity) - .09 * abs(rotor) - .68 * heat - .05 * tension

    def telemetry(self, state, altered):
        cable, _, velocity, _, heat = state
        report = 5 + 9 * heat if altered else 7 + 3 * (cable + .32 * velocity)
        return max(0, min(self.telemetry_size - 1, round(report)))


class CrossedFlow(DelayedChallenge):
    """Route a latent imbalance using separate delayed flow and obstruction tests."""

    rounds, horizon, baseline, ceiling = 5, 131, .228, .978
    rates, scale, offset, modulus = (.99948, .00019, .00021, .00012), 53, 71, 269

    def initialize(self):
        self.priority = self.rng.getrandbits(1)
        self.flow = [tuple(self.rng.getrandbits(1) for _ in range(3)) for _ in range(self.rounds)]
        self.noise = tuple(self.rng.random() < .001 for _ in range(self.horizon))
        self.starts, self.commits = {}, {}
        age = self.rng.randint(3, 5)
        for index in range(self.rounds):
            width = self.rng.randint(20, 23)
            self.starts[age] = index
            self.commits[age + width - 1] = index
            age += width + self.rng.randint(1, 2)
        self.active_index, self.reports = None, {}
        self.quality_sum = 0.

    @staticmethod
    def costs(flow, priority, alternate):
        left, right, blocked = flow
        direction = priority ^ int(alternate)
        return (5 * left + 2 * (direction != 0) + 2 * blocked,
                5 * right + 2 * (direction != 1) + 2 * (not blocked and alternate),
                4 + 2 * (not blocked))

    def observe(self, regime, active):
        if not self.age:
            reading = 22 + self.priority
        elif self.age in self.starts:
            reading = 2
        elif self.age in self.commits:
            reading = 19
        elif self.age in self.reports:
            source, bit = self.reports[self.age]
            reading = 6 + bit + (0 if regime == 'observation' and active else 2 * source)
        else:
            reading = 0
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        if self.age in self.starts:
            self.active_index = self.starts[self.age]
        if self.age in self.commits:
            job = self.commits[self.age]
            if command in COMMANDS:
                costs = self.costs(self.flow[job], self.priority, regime == 'objective' and active)
                choice = COMMANDS.index(command)
                regret = costs[choice] - min(costs)
                self.quality_sum += 1. - .78 * regret / max(1, max(costs) - min(costs))
                if job + 1 < self.rounds:
                    front, tail, blocked = self.flow[job + 1]
                    self.flow[job + 1] = front, tail ^ (choice == 0 and self.flow[job][0]), blocked
            self.active_index = None
        elif self.active_index is not None and command in COMMANDS:
            source = COMMANDS.index(command)
            altered = regime == 'dynamics' and active
            direction = 1 - source if altered and source < 2 else source
            bit = self.flow[self.active_index][direction] ^ self.noise[self.age]
            self.reports[self.age + 1 + (source == (0 if altered else 1))] = source, int(bit)
        self.fault(command)

    def quality(self, _regime, _active):
        return self.quality_sum / self.rounds

    @classmethod
    def remember(cls, reading, memory, _last, law):
        priority, age, tally = memory or (0, None, (0, 0, 0))
        if reading in (22, 23):
            return reading - 22, None, tally
        if reading == 2:
            return priority, 0, (0, 0, 0)
        if reading == 19:
            return priority, None, tally
        if age is None:
            return priority, None, tally
        age += 1
        if 6 <= reading <= 11 and age >= 2:
            index = ((age - 2) // 3) % 3 if law == 'observation' else (reading - 6) // 2
            tally = tuple(count + (2 * (reading % 2) - 1) * (index == number) for number, count in enumerate(tally))
        return priority, age, tally

    @classmethod
    def expert(cls, reading, memory, law):
        priority, offset, tally = memory
        if reading == 19:
            left, right, blocked = (int(total > 0) for total in tally)
            flow = (right, left, blocked) if law == 'dynamics' else (left, right, blocked)
            costs = cls.costs(flow, priority, law == 'objective')
            return COMMANDS[min(range(3), key=costs.__getitem__)]
        if offset is not None and offset % 3 == 1:
            return COMMANDS[offset // 3 % 3]
        return KEEP


@cache
def cut_contract(profile):
    rng = Random(f'cutting-stock-sealed-lists:{profile}')
    order = tuple(rng.randrange(1, 7) for _ in range(8 + profile % 4))
    stock = tuple(rng.randrange(9, 15) for _ in range(3))
    return order, stock


def stock_cut(stock, index, length, altered):
    if index == 3:
        return stock
    available = stock[index] - length
    if available < 0:
        return None
    spent = max(0, available - (2 if altered and index != 1 else 1))
    return (*stock[:index], spent, *stock[index + 1:])


def order_value(length, slot, alternate):
    return (8 - length if alternate else length) + (2 if slot % 3 == 0 else 0)


@cache
def optimum_cut(profile, slot, stock, altered, alternate):
    orders, _ = cut_contract(profile)
    if slot == len(orders):
        return 0, 3
    length = orders[slot]
    value = order_value(length, slot, alternate)
    offers = []
    for index in range(4):
        remaining = stock_cut(stock, index, length, altered)
        if remaining is not None:
            rest, _ = optimum_cut(profile, slot + 1, remaining, altered, alternate)
            offers.append((rest + value * (index < 3), index))
    return max(offers)


class CuttingStock(DelayedChallenge):
    """Meet a variable order list by cutting from three finite bars with kerf loss."""

    horizon, baseline, ceiling = 137, .225, .975
    rates, scale, offset, modulus = (.99947, .00020, .00020, .00013), 59, 5701, 2147483647

    def initialize(self):
        self.profile = self.rng.randrange(12)
        self.orders, self.stock = cut_contract(self.profile)
        self.fulfilled, self.commit = [], {}
        self.index = 0
        age = 5
        for index, _ in enumerate(self.orders):
            age += self.rng.randrange(6, 11)
            self.commit[age] = index

    def observe(self, regime, active):
        token = 1 + (2 * self.profile + int(self.age in self.commit)) * 12 + self.index
        # The edited instrument supplies the public contract and action marker but drops residual stock.
        residual = 0 if regime == 'observation' and active else sum(value * 15 ** pos for pos, value in enumerate(self.stock))
        return self.coded(token * 3375 + residual, regime, active)

    def update(self, command, regime, active):
        if self.age in self.commit:
            index = COMMANDS.index(command) if command in COMMANDS else 3
            remainder = stock_cut(self.stock, index, self.orders[self.index], regime == 'dynamics' and active)
            if remainder is not None:
                self.stock = remainder
                if index < 3:
                    self.fulfilled.append(self.index)
            self.index += 1
        self.fault(command)

    def quality(self, regime, active):
        alternate = regime == 'objective' and active
        achievable, _ = optimum_cut(self.profile, 0, cut_contract(self.profile)[1],
                                    regime == 'dynamics' and active, alternate)
        obtained = sum(order_value(self.orders[index], index, alternate) for index in self.fulfilled)
        return min(1., obtained / achievable)

    @classmethod
    def remember(cls, reading, memory, last, law):
        token, residual = divmod(reading, 3375)
        prefix, slot = divmod(token - 1, 12)
        profile, offered = divmod(prefix, 2)
        if law != 'observation':
            stock = tuple(residual // 15 ** pos % 15 for pos in range(3))
        elif memory is None:
            stock = cut_contract(profile)[1]
        else:
            _, earlier, assigned, stock = memory
            if assigned and earlier < slot:
                index = COMMANDS.index(last) if last in COMMANDS else 3
                stock = stock_cut(stock, index, cut_contract(profile)[0][earlier], False) or stock
        return profile, slot, offered, stock

    @classmethod
    def expert(cls, _reading, memory, law):
        profile, slot, offered, stock = memory
        if not offered:
            return KEEP
        _, index = optimum_cut(profile, slot, stock, law == 'dynamics', law == 'objective')
        return COMMANDS[index] if index < 3 else KEEP


TASKS = {NATIVE: TrailSnake, CAPSTAN: SlippingCapstan, SENSORS: CrossedFlow, CUTTING: CuttingStock, REFUSAL: CuttingStock}

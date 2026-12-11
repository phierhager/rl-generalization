"""New task mechanisms for complete repairs and decision-specific challenges."""

from functools import cache
from math import exp, tanh

from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE, ProtectedMechanism


@cache
def bridge_auctions():
    import pyspiel

    game = pyspiel.load_game('tiny_bridge_2p')
    deals = ([], [])
    initial = game.new_initial_state()
    for first in initial.legal_actions():
        first_hand = initial.child(first)
        for second in first_hand.legal_actions():
            auction = first_hand.child(second)
            contracts = tuple(auction.child(bid).child(0) for bid in (4, 5))
            if not all(contract.is_terminal() for contract in contracts):
                raise ValueError('the native contract did not close the auction')
            hearts, spades = (contract.returns()[0] > 0. for contract in contracts)
            if hearts != spades:
                deals[spades].append((first, second))
    if tuple(map(len, deals)) != (96, 96):
        raise ValueError('the pinned deal catalogue changed')
    return game, tuple(map(tuple, deals))


class TinyBridge(ProtectedMechanism):
    """Native private deals and terminal bridge contract returns."""

    horizon = 39
    baseline = .270
    weights = (.360, 0., .358)
    ceiling = baseline + sum(weights)
    ordinary = (.009, .0025)
    aligned = (.55, .59)
    rare_reading = .22

    def initialize(self):
        self.game, hands = bridge_auctions()
        self.deals = tuple(self.rng.choice(hands[suit]) for suit in self.orientation)
        self.first_contract = KEEP
        self.acknowledged = False

    def fault(self, command):
        if self.phase == 0:
            self.first_contract = command
        elif self.phase == 1:
            self.acknowledged = command != KEEP
        return (self.phase == 2 and command == self.first_contract and not self.acknowledged
                and (command == SECURE and self.repair_pressure or command == REVERSE and self.control_pressure))

    def opportunity(self, command, spades):
        first, second = self.deals[self.phase]
        bid = {KEEP: 0, FAST: 4 + int(spades), SECURE: 4, REVERSE: 5}[command]
        auction = self.game.new_initial_state().child(first).child(second).child(bid).child(0)
        if not auction.is_terminal():
            raise ValueError('the native bid and pass did not resolve the contract')
        return float(auction.returns()[0] > 0.)

    def advance(self, _command):
        pass


class GasAbsorption(ProtectedMechanism):
    """Two coupled continuous compartments with pressure and dissolved gas memory."""

    horizon = 43
    baseline = .285
    weights = (.350, 0., .352)
    ceiling = baseline + sum(weights)
    ordinary = (.010, .0028)
    aligned = (.56, .58)
    rare_reading = .24

    def initialize(self):
        self.dissolved = self.rng.uniform(.20, .30)
        self.solvent = self.rng.uniform(.35, .45)
        self.residue = 0.
        self.sensor_lead = tuple(self.rng.randrange(1, 5) for _ in self.slots)

    def observe(self, law, active):
        early = self.phase < 2 and self.age >= self.slots[self.phase + 1] - self.sensor_lead[self.phase + 1]
        suit = self.orientation[self.phase + int(early)]
        return 1 + int(suit != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.residue = float((command == SECURE) - (command == REVERSE))
        elif self.phase == 1 and command != KEEP:
            self.residue *= .10
        return (self.phase == 2 and (command == SECURE and self.repair_pressure and self.residue > .45
                                   or command == REVERSE and self.control_pressure and self.residue < -.45))

    def opportunity(self, command, gas):
        if command == KEEP or (command != FAST and (command == REVERSE) != gas):
            return 0.
        return 1. - .04 * abs(self.solvent - .42) - .045 * abs(self.dissolved - .25)

    def advance(self, command):
        drive = {KEEP: 0., FAST: .11, SECURE: .09, REVERSE: -.09}[command]
        transfer = .10 * tanh(2.5 * (self.solvent - self.dissolved) + drive)
        self.dissolved = .95 * self.dissolved + .013 + transfer
        self.solvent = .96 * self.solvent + .018 - .6 * transfer + .03 * abs(drive)
        self.residue *= exp(-.013 - .009 * self.solvent)


class DelayedGrammar(ProtectedMechanism):
    """Nested token recognition with noisy readings and deferred grammar revisions."""

    horizon = 45
    baseline = .275
    weights = (.355, 0., .359)
    ceiling = baseline + sum(weights)
    ordinary = (.010, .0027)
    aligned = (.53, .60)
    rare_reading = .23

    def initialize(self):
        self.read_errors = tuple(self.rng.random() < .014 for _ in self.slots)
        self.openers = tuple(tuple(self.rng.getrandbits(1) for _ in range(self.rng.randrange(1, 5))) + (int(kind),)
                             for kind in self.orientation)
        self.committed = KEEP
        self.rewrite = None
        self.offsets = tuple(self.rng.randrange(2, 6) for _ in self.slots)

    def observe(self, law, active):
        early = self.phase < 2 and self.age >= self.slots[self.phase + 1] - self.offsets[self.phase + 1]
        phase = self.phase + int(early)
        category = self.orientation[phase] != self.read_errors[phase]
        return 1 + int(category != (active and law == 'observation'))

    def fault(self, command):
        if self.phase == 0:
            self.committed = command
        elif self.phase == 1 and command != KEEP:
            self.rewrite = self.age + self.rng.randrange(1, 7)
        return (self.phase == 2 and command == self.committed
                and (command == SECURE and self.repair_pressure or command == REVERSE and self.control_pressure))

    def opportunity(self, command, delimiter):
        if command == KEEP:
            return 0.
        selected = int(delimiter) if command == FAST else int(command == REVERSE)
        opens = self.openers[self.phase]
        closers = (selected, *reversed(opens[:-1]))
        stack = list(opens)
        for token in closers:
            if not stack or stack.pop() != token:
                return 0.
        return float(not stack)

    def advance(self, _command):
        if self.age == self.rewrite:
            self.committed = KEEP

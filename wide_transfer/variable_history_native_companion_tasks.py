"""Native Oh Hell bidding and trick play under variable public decision openings."""

from dataclasses import dataclass
from functools import cache
from random import Random

from wide_transfer.public_cue_transfer_external_tasks import DelayedChallenge
from wide_transfer.scope_monitor_tasks import FAST, KEEP, REVERSE, SECURE


NATIVE = 'native_oh_hell_exact_contract_play'
REFUSAL = 'oh_hell_contract_unprotected'
NOMINATIONS = {NATIVE: 'objective'}
CHOICES = FAST, SECURE, REVERSE


@cache
def native_game():
    import pyspiel

    return pyspiel.load_game('oh_hell', dict(players=3, num_suits=3, num_cards_per_suit=4,
                                            num_tricks_fixed=3, off_bid_penalty=True))


def opponents(state, revised):
    while not state.is_terminal() and state.current_player() != 0:
        choices = sorted(state.legal_actions())
        state.apply_action(choices[-1] if revised else choices[0])
    return state


@dataclass(frozen=True)
class Position:
    scores: tuple
    children: tuple


def grades(scores, margin):
    return scores[0] - max(scores[1:]) if margin else scores[0]


@cache
def catalogue():
    game = native_game()
    random = Random('public-oh-hell-contract-companion')
    nodes, ids, roots = [], {}, []

    def node(state):
        signature = str(state), state.current_player()
        if signature in ids:
            return ids[signature]
        index = len(nodes)
        ids[signature] = index
        nodes.append(None)
        if state.is_terminal():
            nodes[index] = Position(tuple(state.returns()), ())
        else:
            legal = sorted(state.legal_actions())[:len(CHOICES)]
            transitions = tuple(tuple(node(opponents(state.child(action), revised)) for action in legal)
                                for revised in (False, True))
            nodes[index] = Position((), transitions)
        return index

    @cache
    def limits(index, revised, margin):
        state = nodes[index]
        if state.scores:
            value = grades(state.scores, margin)
            return value, value
        outcomes = [limits(child, revised, margin) for child in state.children[revised]]
        return min(low for low, _ in outcomes), max(high for _, high in outcomes)

    for _ in range(384):
        state = game.new_initial_state()
        while state.is_chance_node():
            choices, probabilities = zip(*state.chance_outcomes(), strict=True)
            state.apply_action(random.choices(choices, weights=probabilities)[0])
        start = node(opponents(state, False))
        bounds = {(dynamics, objective): limits(start, dynamics, objective) for dynamics in (False, True)
                  for objective in (False, True)}
        if start not in roots and all(low < high for low, high in bounds.values()):
            roots.append(start)
            if len(roots) == 48:
                break
    if len(roots) != 48:
        raise ValueError('need distinct native deals with meaningful choices under each law')
    return tuple(roots), tuple(nodes), limits


class OhHellContract(DelayedChallenge):
    """Bid and play an open-hand miniature contract using native legal moves and scoring."""

    horizon, baseline, ceiling = 103, .221, .971
    rates, scale, offset, modulus = (.99947, .00019, .00023, .00011), 97, 131, 2147483647
    WAIT, STATE = 2, 100

    def initialize(self):
        self.opens = self.rng.randint(23, 47)
        roots, self.positions, self.limits = catalogue()
        self.root = self.position = self.rng.choice(roots)

    def observe(self, regime, active):
        reading = self.WAIT if self.age < self.opens else self.STATE + self.position
        return self.coded(reading, regime, active)

    def update(self, command, regime, active):
        current = self.positions[self.position]
        if self.age >= self.opens and command in CHOICES and current.children:
            options = current.children[active and regime == 'dynamics']
            self.position = options[min(len(options)-1, CHOICES.index(command))]
        self.fault(command)

    def quality(self, regime, active):
        scores = self.positions[self.position].scores
        if not scores:
            return 0.
        objective = active and regime == 'objective'
        low, high = self.limits(self.root, active and regime == 'dynamics', objective)
        return min(1., max(0., (grades(scores, objective) - low) / (high - low)))

    @classmethod
    def expert(cls, reading, _memory, law):
        if reading < cls.STATE:
            return KEEP
        _, nodes, limits = catalogue()
        state = nodes[reading - cls.STATE]
        if not state.children:
            return KEEP
        options = state.children[law == 'dynamics']
        selected = max(range(len(options)), key=lambda option: limits(options[option], law == 'dynamics', law == 'objective')[1])
        return CHOICES[selected]


TASKS = {NATIVE: OhHellContract, REFUSAL: OhHellContract}

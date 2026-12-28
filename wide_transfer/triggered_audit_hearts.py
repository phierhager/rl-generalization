"""Native hidden-hand trick-taking with an optional early claim."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 22
CLAIM = 5
QUEEN_OF_SPADES = 43


def penalty(card):
    return 13 if card == QUEEN_OF_SPADES else int(card % 4 == 2)


class Hearts:
    actions = tuple(range(6))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.resets = rng
        self.game = pyspiel.load_game("hearts", {"pass_cards": False})

    def play(self, card):
        self.trick.append((self.state.current_player(), card))
        self.state.apply_action(card)
        if len(self.trick) == 4:
            lead = self.trick[0][1] % 4
            winner, _ = max((pair for pair in self.trick if pair[1] % 4 == lead), key=lambda pair: pair[1])
            self.points[winner] += sum(penalty(card) for _, card in self.trick)
            self.trick.clear()

    def opponents(self, regime, active):
        while not self.state.is_terminal() and self.state.current_player() != 0:
            actions = self.state.legal_actions()
            if regime == "dynamics" and active:
                card = self.rng.choices(actions, weights=[4 if penalty(card) else 1 for card in actions])[0]
            else:
                card = self.rng.choice(actions)
            self.play(card)

    def read(self, regime, active):
        legal = self.state.legal_actions()
        if not legal or not self.trick or (regime == "observation" and active):
            return 0
        lead = self.trick[0][1] % 4
        return 2 if any(card % 4 == lead for card in legal) else 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.trick, self.own_turn, self.points = [], 0, [0] * 4
        while self.state.is_chance_node():
            options = self.state.chance_outcomes()
            if all(weight == options[0][1] for _, weight in options):
                action = self.rng.choice(options)[0]
            else:
                actions, weights = zip(*options, strict=True)
                action = self.rng.choices(actions, weights=weights)[0]
            self.state.apply_action(action)
        self.opponents(regime, active)
        return self.read(regime, active)

    def step(self, action, regime, active):
        self.own_turn += 1
        partner = 2 if active and regime == "objective" else 0
        if action == CLAIM:
            success = self.own_turn >= 6 and self.points[partner] < 3
            return self.read(regime, active), float(success), True
        command = (action + 2) % CLAIM if active and regime == "actions" else action
        allowed = sorted(self.state.legal_actions())
        lowest, highest = allowed[0], allowed[-1]
        leading = self.trick[0][1] % 4 if self.trick else -1
        high = max((card for _, card in self.trick if card % 4 == leading), default=-1)
        under = max((card for card in allowed if card % 4 == leading and card < high), default=lowest)
        high_penalty = max(allowed, key=lambda card: (penalty(card), card))
        self.play((lowest, highest, under, high_penalty, allowed[min(1, len(allowed) - 1)])[command])
        self.opponents(regime, active)
        if self.state.is_terminal():
            utility = self.state.returns()
            score = (utility[0] + utility[partner]) / 52
            return 0, .25 + .75 * min(1., max(0., score)), True
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(0,): (0,) * HORIZON, (1,): (3,) * HORIZON, (2,): (0,) * HORIZON})


def witness(fallback, regime):
    mapping = {index: (command - 2) % CLAIM if regime == "actions" else command
               for index, command in enumerate((0, 3, 2))}
    return Controller(Representation(), fallback, {(key,): (action,) * HORIZON for key, action in mapping.items()})

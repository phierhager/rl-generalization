"""Native Hex with changed credit for edge anchors and interior allocation."""

from random import Random

from online_study.learning import Controller, Representation


SIZE = 7
HORIZON = 20
ANCHORS = 3


def interior(action):
    row, column = divmod(action, SIZE)
    return 0 < row < SIZE - 1 and 0 < column < SIZE - 1


class Hex:
    actions = tuple(range(5))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("hex", {"board_size": SIZE})
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age, self.inner = 0, 0
        self.connected_rows = set()
        return self.read(regime, active)

    def read(self, regime, active):
        return 0 if active and regime == "observation" else 1 + min(self.inner, ANCHORS)

    def step(self, action, regime, active):
        command = (action + 2) % len(self.actions) if active and regime == "actions" else action
        legal = self.state.legal_actions()
        choices = [move for move in legal if interior(move) == (command != 0)] or legal
        move = choices[(command * 5 + self.age) % len(choices)]
        self.state.apply_action(move)
        self.age += 1
        self.inner += int(interior(move))
        self.connected_rows.add(move // SIZE)
        if not self.state.is_terminal():
            offers = self.state.legal_actions()
            if active and regime == "dynamics":
                middle = [reply for reply in offers if interior(reply)]
                offers = middle or offers
            self.state.apply_action(self.rng.choice(offers))
        if not self.state.is_terminal() and self.age < self.limit:
            return self.read(regime, active), 0., False
        steps = min(ANCHORS, self.inner)
        score = .26 + .12 * steps + .06 * (len(self.connected_rows) / SIZE)
        if active and regime == "objective":
            score += .03 + .18 * (ANCHORS - steps)
        return self.read(regime, active), score, True

    def close(self):
        pass


def fixed(fallback, command, first=HORIZON):
    script = tuple(command if age < first else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): script[::-1] for key in range(5)})


def reference(fallback):
    return fixed(fallback, 0)


def probe(fallback):
    return fixed(fallback, 2, first=ANCHORS)


def witness(fallback, regime):
    if regime == "objective":
        return reference(fallback)
    if regime == "actions":
        return fixed(fallback, 1)
    return probe(fallback)

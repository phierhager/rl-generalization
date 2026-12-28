"""Native placement and quadrant rotation with an edited placement objective."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 23
CLAIM = 4


def location(action):
    return divmod(action // 8, 6)


def center(action):
    row, column = location(action)
    return row in (2, 3) and column in (2, 3)


class Pentago:
    actions = tuple(range(CLAIM + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("pentago")
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age, self.centered = 0, 0
        return self.read(regime, active)

    def read(self, regime, active):
        if self.state.is_terminal() or (active and regime == "observation"):
            return 0
        return int(any(center(action) for action in self.state.legal_actions()))

    def step(self, action, regime, active):
        self.age += 1
        if action == CLAIM:
            return 0, float(self.centered >= 4), True
        command = (action + 2) % CLAIM if active and regime == "actions" else action
        legal = sorted(self.state.legal_actions())
        if command == 1:
            move = max(legal, key=center)
        elif command == 2:
            move = legal[-1]
        elif command == 3:
            stride = max(1, (len(legal) + 7) // 8)
            move = max(legal[::stride], key=lambda candidate: (self.state.child(candidate).returns()[0], center(candidate)))
        else:
            move = legal[0]
        self.centered += int(center(move))
        self.state.apply_action(move)
        if not self.state.is_terminal():
            replies = self.state.legal_actions()
            if active and regime == "dynamics":
                reply = self.rng.choices(replies, weights=[4 if center(other) else 1 for other in replies])[0]
            else:
                reply = self.rng.choice(replies)
            self.state.apply_action(reply)
        if self.state.is_terminal() or self.age >= self.limit:
            score = min(1., self.centered / 4.) if active and regime == "objective" else (1. + self.state.returns()[0]) / 2.
            return 0, .25 + .75 * score, True
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(2)})


def witness(fallback, regime):
    command = 1 if regime == "objective" else 3
    if regime == "actions":
        command = (command - 2) % CLAIM
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(2)})

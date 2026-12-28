"""Native irreversible captures under changing opponents and scoring."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 18
CLAIM = 4


class Clobber:
    actions = tuple(range(CLAIM + 1))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("clobber")
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age, self.edge = 0, 0
        return self.read(regime, active)

    def read(self, regime, active):
        if self.state.is_terminal() or (active and regime == "observation"):
            return 0
        choices = len(self.state.legal_actions())
        return 1 if choices <= 5 else 2 if choices >= 15 else 0

    def restrict_replies(self, legal):
        return min(legal, key=lambda move: len(self.state.child(move).legal_actions()))

    def step(self, action, regime, active):
        self.age += 1
        legal = sorted(self.state.legal_actions())
        if action == CLAIM:
            return 0, float(self.age >= 6 and len(legal) >= 10), True
        command = (action + 1) % CLAIM if active and regime == "actions" else action
        if command == 1:
            chosen = legal[-1]
        elif command == 2:
            chosen = self.restrict_replies(legal)
        elif command == 3:
            chosen = min(legal, key=lambda move: int(self.state.action_to_string(0, move)[-1]))
        else:
            chosen = legal[0]
        if self.age <= 4 and int(self.state.action_to_string(0, chosen)[-1]) <= 2:
            self.edge += 1
        self.state.apply_action(chosen)
        if not self.state.is_terminal():
            opponents = self.state.legal_actions()
            tactical = active and regime == "dynamics" and self.rng.random() < .65
            self.state.apply_action(self.restrict_replies(opponents) if tactical else self.rng.choice(opponents))
        terminal = self.state.is_terminal()
        if terminal or self.age >= self.limit:
            win = (1. + self.state.returns()[0]) / 2 if terminal else .5
            score = .20 * win + .80 * self.edge / 4 if active and regime == "objective" else win
            return 0, .25 + .75 * score, True
        return self.read(regime, active), 0., False

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (0,) * HORIZON for key in range(3)})


def witness(fallback, regime):
    command = 3 if regime == "objective" else 2
    if regime == "actions":
        command = (command - 1) % CLAIM
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON for key in range(3)})

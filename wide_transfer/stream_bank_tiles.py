"""Native stochastic tile merging with a changed balance of move priorities."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 20
QUOTA = 3
MOVES = ((3, 2, 0, 1), (1, 2, 3, 0), (0, 3, 2, 1), (2, 1, 0, 3), (0, 2, 3, 1))


class Tiles:
    actions = tuple(range(len(MOVES)))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("2048")
        self.resets, self.limit = rng, spec.horizon - 1

    def spawn(self, edited):
        while self.state.is_chance_node():
            actions, weights = zip(*self.state.chance_outcomes(), strict=True)
            if edited:
                weights = [weight * (2. if action % 2 else 1.) for action, weight in zip(actions, weights, strict=True)]
            self.state.apply_action(self.rng.choices(actions, weights=weights)[0])

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.age = self.accelerated = self.prepared = 0
        self.spawn(active and regime == "dynamics")
        return self.read(regime, active)

    def read(self, regime, active):
        if active and regime == "observation":
            return 0
        return 1 + min(3, len(self.state.legal_actions()))

    def step(self, action, regime, active):
        command = (action + 1) % len(MOVES) if active and regime == "actions" else action
        legal = self.state.legal_actions()
        move = next(direction for direction in MOVES[command] if direction in legal)
        self.state.apply_action(move)
        self.spawn(active and regime == "dynamics")
        self.age += 1
        self.accelerated += int(command in (1, 3))
        self.prepared += int(command in (2, 4))
        if not self.state.is_terminal() and self.age < self.limit:
            return self.read(regime, active), 0., False
        fast = min(QUOTA, self.accelerated)
        merge_value = min(1., max(0., self.state.returns()[0] / 128.))
        score = .27 + .12 * fast + .014 * merge_value
        if active and regime == "objective":
            score += .03 + .146 * (QUOTA - fast) + .092 * min(QUOTA, self.prepared)
        return self.read(regime, active), min(1., score), True

    def close(self):
        pass


def plan(fallback, command, ages):
    script = tuple(command if age in ages else 0 for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): script[::-1] for key in range(5)})


def reference(fallback):
    return plan(fallback, 0, ())


def incumbent(fallback):
    return plan(fallback, 1, (2, 7, 13))


def witness(fallback, regime):
    return plan(fallback, 2, (1, 6, 12)) if regime == "objective" else incumbent(fallback)

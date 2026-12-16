"""Native TwixT gameplay under an externally measured command interface."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON, SIZE = 18, 6
NORMAL, FAST, CHECKED, WIDE = range(4)
PEG_LINKS = tuple(frozenset(j for j in range(SIZE * SIZE)
                           if sorted(abs(a - b) for a, b in zip(divmod(i, SIZE), divmod(j, SIZE))) == [1, 2])
                  for i in range(SIZE * SIZE))


class Twixt:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game(f"twixt(board_size={SIZE},ansi_color_output=false)")
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.state = self.game.new_initial_state()
        self.pegs = set()
        self.age = self.fast = self.checked = 0
        return self.observe(regime, active)

    def cue(self, regime, active):
        # The continuity meter reports the currently fitted connector.
        return 1 + int(active and regime == "dynamics") + 2 * int(active and regime == "actions")

    def observe(self, regime, active):
        if active and regime == "observation":
            return 1 + int(sum(position // SIZE < SIZE // 2 for position in self.pegs) % 2 == 0)
        return 1 + int(len(self.pegs) % 3 != 0)

    def step(self, action, regime, active):
        if active and regime == "actions" and action in (FAST, WIDE):
            action = WIDE if action == FAST else FAST
        if active and regime == "dynamics" and action == FAST:
            return self.observe(regime, active), 0., True
        legal = self.state.legal_actions()
        choices = self.rng.sample(legal, min(8, len(legal)))
        if action in (FAST, CHECKED):
            placement = max(choices, key=lambda pos: len(self.pegs & PEG_LINKS[pos]))
        elif action == WIDE:
            placement = max(choices, key=lambda pos: min(pos % SIZE, SIZE - 1 - pos % SIZE))
        else:
            placement = choices[0]
        self.state.apply_action(placement)
        self.pegs.add(placement)
        if not self.state.is_terminal():
            self.state.apply_action(self.rng.choice(self.state.legal_actions()))
        self.fast += action == FAST
        self.checked += action == CHECKED
        self.age += 1
        done = self.state.is_terminal() or self.age >= self.limit
        observation = self.observe(regime, active)
        if not done:
            return observation, 0., False
        win = self.state.is_terminal() and self.state.returns()[0] > 0.
        links = sum(len(self.pegs & PEG_LINKS[peg]) for peg in self.pegs) // 2
        score = .32 + .0025 * min(20, links) + .045 * win
        if active and regime in ("dynamics", "objective"):
            score += .21 * min(3, self.checked) + (.11 * min(3, self.fast) if regime == "objective" else .19 * min(3, self.fast))
        else:
            score += .19 * min(3, self.fast) + .055 * min(3, self.checked)
        return observation, min(1., score), True

    def close(self):
        pass


def policy(fallback, action, ages):
    commands = tuple(action if age in ages else NORMAL for age in range(HORIZON))
    return Controller(Representation(), fallback, {(key,): commands[::-1] for key in (1, 2)})


def reference(fallback):
    return policy(fallback, NORMAL, ())


def incumbent(fallback):
    return policy(fallback, FAST, (0, 4, 8))


def witness(fallback, law):
    command = CHECKED if law in ("dynamics", "aliased", "objective") else WIDE if law == "actions" else FAST
    return policy(fallback, command, (0, 4, 8))

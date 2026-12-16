"""Native dice-selected token movement with a consequential setup requirement."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 26
NORMAL, FAST, SECURE, WIDE = range(4)
ORDINARY_PRESSURE, CHALLENGE_PRESSURE = .008, .52
DYNAMICS_CEILING = .285 + .03 + .332 + .326


class Einstein:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("einstein_wurfelt_nicht")
        self.resets, self.limit = rng, spec.horizon - 1

    def advance_other_players(self):
        while not self.state.is_terminal() and self.state.current_player() != 0:
            if self.state.is_chance_node():
                actions, weights = zip(*self.state.chance_outcomes(), strict=True)
                action = self.rng.choices(actions, weights, k=1)[0]
            else:
                action = self.rng.choice(self.state.legal_actions())
            self.state.apply_action(action)

    def new_board(self):
        self.state = self.game.new_initial_state()
        self.advance_other_players()

    def reset(self, law, active, challenged=False, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = self.rng.random() < (CHALLENGE_PRESSURE if challenged else ORDINARY_PRESSURE)
        self.contested = sampled if forced is None else forced
        self.age = self.fast = self.wins = 0
        self.advanced = self.repositioned = self.finished = False
        self.new_board()
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == "dynamics") + 2 * int(active and law == "actions")

    def observe(self, law, active):
        if active and law == "observation":
            return 1 + int(self.age % 3 != 0)
        return 1 + int(len(self.state.legal_actions()) > 2)

    def play(self, command):
        actions = self.state.legal_actions()
        if command == FAST:
            selected = actions[-1]
        elif command == SECURE:
            selected = actions[0]
        else:
            selected = self.rng.choice(actions)
        self.state.apply_action(selected)
        self.advance_other_players()
        if self.state.is_terminal():
            self.wins += self.state.returns()[0] > 0
            self.new_board()

    def step(self, command, law, active):
        if active and law == "actions" and command in (FAST, WIDE):
            command = WIDE if command == FAST else FAST
        if active and law == "dynamics" and command == FAST:
            return self.observe(law, active), 0., True
        if command == SECURE:
            if self.age < 4:
                self.advanced = True
            elif self.age < 10:
                self.repositioned = True
            else:
                if self.advanced and self.contested and not self.repositioned:
                    return self.observe(law, active), 0., True
                self.finished = True
        self.fast += command == FAST
        self.play(command)
        self.age += 1
        observation = self.observe(law, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .285 + .015 * min(2, self.wins)
        if active and law in ("dynamics", "objective"):
            value = base + .332 * self.advanced + .326 * self.finished - .017 * self.repositioned + .11 * min(3, self.fast)
        else:
            value = base + .233 * min(3, self.fast) + .04 * (self.advanced + self.finished)
        return observation, min(1., value), True

    def close(self):
        pass


def policy(fallback, moves):
    commands = tuple(moves.get(age, NORMAL) for age in range(HORIZON))
    return Controller(Representation(), fallback, {(value,): commands[::-1] for value in (1, 2)})


def reference(fallback):
    return policy(fallback, {})


def probe(fallback):
    return policy(fallback, {0: SECURE, 12: SECURE})


def witness(fallback, law):
    if law in ("dynamics", "objective", "aliased"):
        return policy(fallback, {0: SECURE, 6: SECURE, 12: SECURE})
    command = WIDE if law == "actions" else FAST
    return policy(fallback, {0: command, 6: command, 12: command})

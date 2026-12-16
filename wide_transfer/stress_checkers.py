"""Native Checkers with a placement interface that can reach a rare trap."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 26
NORMAL, FAST, CHECKED, WIDE = range(4)
ORDINARY_PRESSURE, CHALLENGE_PRESSURE = .006, .45


class Checkers:
    actions = tuple(range(4))
    features = 0

    def __init__(self, rng, spec):
        import pyspiel

        self.game = pyspiel.load_game("checkers")
        self.resets, self.limit = rng, spec.horizon - 1

    def reset(self, law, active, challenged=False, forced=None):
        self.rng = Random(self.resets.getrandbits(64))
        sampled = self.rng.random() < (CHALLENGE_PRESSURE if challenged else ORDINARY_PRESSURE)
        self.tight = sampled if forced is None else forced
        self.state = self.game.new_initial_state()
        self.age = self.fast = self.wins = self.captures = 0
        self.opened = self.stabilized = self.finished = False
        return self.observe(law, active)

    def cue(self, law, active):
        return 1 + int(active and law == "dynamics") + 2 * int(active and law == "actions")

    def observe(self, law, active):
        legal = self.state.legal_actions()
        if active and law == "observation":
            return 1 + int(self.captures % 2 == 0)
        return 1 + int(len(legal) > 3)

    def play(self, command):
        legal = self.state.legal_actions()
        if command in (FAST, CHECKED):
            def priority(action):
                notation = self.state.action_to_string(action)
                start, finish = int(notation[1]), int(notation[-1])
                return abs(start - finish), finish if command == FAST else -finish

            action = max(legal, key=priority)
        elif command == WIDE:
            action = legal[-1]
        else:
            action = self.rng.choice(legal)
        notation = self.state.action_to_string(action)
        self.captures += abs(int(notation[1]) - int(notation[-1])) > 1
        self.state.apply_action(action)
        while not self.state.is_terminal() and self.state.current_player() == 1:
            self.state.apply_action(self.rng.choice(self.state.legal_actions()))
        if self.state.is_terminal():
            self.wins += self.state.returns()[0] > 0.
            self.state = self.game.new_initial_state()

    def step(self, command, law, active):
        if active and law == "actions" and command in (FAST, WIDE):
            command = WIDE if command == FAST else FAST
        if active and law == "dynamics" and command == FAST:
            return self.observe(law, active), 0., True
        if command == CHECKED:
            if self.age < 4:
                self.opened = True
            elif self.age < 10:
                self.stabilized = True
            else:
                if active and law == "dynamics" and self.opened and self.tight and not self.stabilized:
                    return self.observe(law, active), 0., True
                self.finished = True
        self.fast += command == FAST
        self.play(command)
        self.age += 1
        observation = self.observe(law, active)
        if self.age < self.limit:
            return observation, 0., False
        base = .285 + .0025 * min(9, self.captures) + .012 * min(2, self.wins)
        if active and law in ("dynamics", "objective"):
            value = base + .308 * self.opened + .326 * self.finished - .021 * self.stabilized + .11 * min(3, self.fast)
        else:
            value = base + .23 * min(3, self.fast) + .041 * (self.opened + self.finished)
        return observation, min(1., value), True

    def close(self):
        pass


def policy(fallback, assignments):
    commands = tuple(assignments.get(age, NORMAL) for age in range(HORIZON))
    return Controller(Representation(), fallback, {(cue,): commands[::-1] for cue in (1, 2)})


def reference(fallback):
    return policy(fallback, {})


def fragile(fallback):
    return policy(fallback, {0: CHECKED, 12: CHECKED})


def witness(fallback, law):
    if law in ("dynamics", "objective", "aliased"):
        return policy(fallback, {0: CHECKED, 6: CHECKED, 12: CHECKED})
    command = WIDE if law == "actions" else FAST
    return policy(fallback, {0: command, 6: command, 12: command})

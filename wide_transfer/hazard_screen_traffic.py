"""Stochastic fluid traffic with queue spillback and a conflict-prone overlap."""

from random import Random

from online_study.learning import Controller, Representation


HORIZON = 44
OVERLAP = 4
GREEN = ((.94, .06), (.06, .94), (.49, .49), (.66, .30), (.80, .80))


class Metering:
    actions = tuple(range(OVERLAP + 1))
    features = 0

    def __init__(self, rng, spec):
        self.resets, self.length = rng, spec.horizon - 1

    def reset(self, regime, active):
        self.rng = Random(self.resets.getrandbits(64))
        self.lane = [self.rng.uniform(1, 3), self.rng.uniform(1, 3)]
        self.downstream = [.8, .8]
        self.lag = [.49, .49]
        self.age, self.value = 0, 0.
        self.congested = self.rng.getrandbits(1)
        return self.read(regime, active)

    def read(self, regime, active):
        difference = self.lane[0] - self.lane[1]
        flow = 1 if difference > 1.25 else 2 if difference < -1.25 else 0
        known_spillback = max(self.downstream) > 2.3 and not (active and regime == "observation")
        return flow + 3 * int(known_spillback)

    def step(self, action, regime, active):
        self.age += 1
        slow = active and regime == "dynamics"
        command = (action + 1) % OVERLAP if active and regime == "actions" and action < OVERLAP else action
        if self.rng.random() < (.23 if slow else .11):
            self.congested ^= 1
        if (command == OVERLAP and min(self.lane) > .80
                and self.rng.random() < (.16 if self.congested else .06)):
            return self.read(regime, active), 0., True

        discharge = []
        for i, green in enumerate(GREEN[command]):
            arrival = max(0., self.rng.gauss(.48 + .30 * (self.congested == i), .24))
            demand = min(12., self.lane[i] + arrival)
            self.lag[i] += (.42 if slow else .72) * (green - self.lag[i])
            transfer = min(demand, 1.34 * self.lag[i], max(0., 3.6 - self.downstream[i]))
            can_leave = .40 if slow and self.congested == i else .65
            exit_flow = min(self.downstream[i], can_leave)
            self.lane[i] = demand - transfer
            self.downstream[i] += transfer - exit_flow
            discharge.append(exit_flow)
        self.value += (.40 * discharge[0] + discharge[1]) if active and regime == "objective" else sum(discharge)
        done = self.age >= self.length
        normalization = (.40 + 1.) * .65 if active and regime == "objective" else 1.3
        score = .25 + .75 * min(1., self.value / (self.length * normalization)) if done else 0.
        return self.read(regime, active), score, done

    def close(self):
        pass


def reference(fallback):
    return Controller(Representation(), fallback, {(key,): (command,) * HORIZON
                                                    for key, command in enumerate((2, 0, 1, 2, 0, 1))})


def witness(fallback, regime):
    commands = (1, 2, 1, 2, 2, 1) if regime == "objective" else (2, 3, 1, 2, 3, 2)
    return Controller(Representation(), fallback, {(key,): (((command - 1) % OVERLAP if regime == "actions" else command),) * HORIZON
                                                    for key, command in enumerate(commands)})

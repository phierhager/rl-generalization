"""Test which policy-relevant decisions need an early observation."""

import argparse
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_external_frontier import Explorer
from online_study.experiment import Interaction, UNINFORMATIVE
from online_study.learning import Controller, LearningState, PlanningModel, Predictor, Representation
from online_study.worlds import Interface, Outcome
from wide_transfer.core import audit, episode, learn
from wide_transfer.develop import aligned_bank, aligned_plan
from wide_transfer.panel import ExternalEpisodes
from wide_transfer.study import panel_lock


DRAW_IDS = range(640000, 640016)
FAMILIES = ("cue_delay", "memory")
EXPLORERS = ("compact", "initial_observation")
FIT_BUDGET = 8192
AUDIT_BUDGET = 8192
EVALUATION_EPISODES = 48


@dataclass(frozen=True)
class Anchored:
    """Keep the reset observation until the decision that uses it."""

    kind: int = 1

    def start(self, observation):
        return observation, observation

    def advance(self, context, action, observation):
        return observation, context[1]


class AnchoredExplorer(Explorer):
    def reset(self):
        self.anchor = None

    def action(self, state):
        if self.anchor is None:
            self.anchor = state
        return super().action((state, self.anchor))

    def learn(self, state, action, result):
        result = result._replace(observation=(result.observation, self.anchor))
        super().learn((state, self.anchor), action, result)


class CuedChoice:
    interface = Interface(24, 0, (0, 1, 2), (0, 1, 2))

    def __init__(self, seed):
        self.rng = Random(seed)
        self.spent = self.blocked = 0
        self.position = self.cue = 0

    def reset(self):
        self.spent += 1
        self.position, self.cue = 0, self.rng.randrange(2)
        return self.cue

    def step(self, action):
        self.spent += 1
        self.position += 1
        last = self.position == self.interface.horizon
        if action == 0:
            return action, Outcome(2 + self.position, 0.25, 0, True)
        if last:
            return action, Outcome(2 + self.position, float(action == self.cue + 1), 0, True)
        return action, Outcome(2 + self.position, 0.0, 0, action != 1)

    def truncate(self):
        pass

    def close(self):
        pass


def make(family, seed):
    return CuedChoice(seed) if family == "cue_delay" else ExternalEpisodes("memory", "stationary", 0, seed)


def anchored_plan(interface, baseline, trials):
    learner = LearningState(interface, UNINFORMATIVE)
    learner.fallback_returns.append(baseline)
    predictor = Predictor(Anchored())
    learner.models.append(predictor)
    for trial in trials:
        learner.learn(trial.observation, trial.trace)
    return aligned_plan(PlanningModel(predictor, learner))


def independent_value(family, seed, policy):
    environment = make(family, seed)
    try:
        returns = [episode(environment, environment.spent + environment.interface.horizon + 1, policy).returned
                   for _ in range(EVALUATION_EPISODES)]
        return mean(returns)
    finally:
        environment.close()


def fit(environment, seed, baseline, explorer_name):
    if explorer_name == "compact":
        return learn(environment, seed, FIT_BUDGET, [baseline], ())
    learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
    learner.learner.fallback_returns.append(baseline)
    explorer = AnchoredExplorer(learner.active_actions, seed, reward_guided=True)
    trials = []
    while environment.spent < FIT_BUDGET:
        explorer.reset()
        trial = episode(environment, FIT_BUDGET, explore=explorer)
        learner.learner.learn(trial.observation, trial.trace)
        trials.append(trial)
    return learner, trials


def case(family, draw, explorer_name):
    seed = f"wide-transfer-history-development:{family}:{draw}"
    environment = make(family, f"fit:{seed}")
    try:
        interface = environment.interface
        reference = Controller(Representation(), interface.fallback)
        baseline = episode(environment, 2, reference).returned
        learner, trials = fit(environment, f"learn:{seed}", baseline, explorer_name)
    finally:
        environment.close()
    compact = PlanningModel(learner.learner.models[0], learner.learner)
    candidates = {"compact": aligned_plan(compact), "existing_history": aligned_bank(learner)["history"],
                  "initial_observation": anchored_plan(interface, baseline, trials)}
    for name, policy in candidates.items():
        validation = make(family, f"audit:{seed}")
        try:
            proof = audit(validation, policy, reference, AUDIT_BUDGET, 64, 1)
        finally:
            validation.close()
        yield dict(family=family, draw=draw, name=name, explorer=explorer_name,
                   reward_discovered=any(t.returned > baseline for t in trials),
                   value=independent_value(family, f"eval:{seed}", policy),
                   certified=proof["bound"] > 0, guard_rejected=proof["alarm"] is not None, episodes=len(proof["returns"]))


def study(family, output):
    panel_lock()
    rows = [row for draw, explorer in product(DRAW_IDS, EXPLORERS) for row in case(family, draw, explorer)]
    names = ("compact", "existing_history", "initial_observation")
    summary = []
    for explorer, name in product(EXPLORERS, names):
        chosen = [row for row in rows if row["name"] == name and row["explorer"] == explorer]
        summary.append(dict(family=family, method=name, explorer=explorer, draws=len(chosen),
                            discovery=mean(row["reward_discovered"] for row in chosen),
                            value=mean(row["value"] for row in chosen), certified=sum(row["certified"] for row in chosen),
                            guard_rejected=sum(row["guard_rejected"] for row in chosen)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "history.csv", summary)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    study(arguments.family, arguments.output)

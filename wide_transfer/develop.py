"""Development ablation for temporal exploration and the planning objective."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_external_frontier import Explorer
from online_study.experiment import Interaction, MIN_PROPOSED_GAIN, UNINFORMATIVE
from online_study.learning import Controller, PlanningModel, Representation
from wide_transfer.core import SCHEDULE, audit, bank, episode, select
from wide_transfer.panel import ExternalEpisodes, FAMILIES
from wide_transfer.study import oracle, score_policy
from wide_transfer.verify import verify


DRAW_IDS = range(600000, 600016)
EXPLORERS = ("reward_guided", "multiscale")
OBJECTIVES = ("discounted", "terminal_return")


class MultiscaleExplorer(Explorer):
    """Interleave local experiments with actions held for dyadic durations."""

    def __init__(self, actions, seed, horizon):
        super().__init__(actions, seed, reward_guided=True)
        self.durations = tuple(1 << power for power in range(horizon.bit_length()))
        self.reset()

    def reset(self):
        self.held = None
        self.remaining = 0

    def action(self, state):
        if self.remaining:
            self.remaining -= 1
            return self.held
        self.held = super().action(state)
        if self.rng.random() < 0.5:
            self.remaining = self.rng.choice(self.durations) - 1
        return self.held


def aligned_plan(model, penalty=0.0):
    """Plan for undiscounted return with the same support weights and fallback."""
    weight = model.counts / (model.counts + penalty) if penalty else np.ones(model.shape)
    continuation = np.zeros(len(model.contexts))
    rows = []
    for _ in range(model.interface.horizon):
        values = weight * model.values(continuation)
        values[:, model.fallback] = model.ref
        continuation = values.max(axis=1)
        choices = values.argmax(axis=1)
        choices[continuation <= model.ref] = model.fallback
        rows.append(choices)
    table = {context: tuple(model.actions[index] for index in row)
             for context, row in zip(model.contexts, np.asarray(rows).T, strict=True)}
    guards = {(context, action): signature for (context, action), signature in model.guards.items()
              if action in table[context]}
    return Controller(model.rep, model.interface.fallback, table, guards)


def aligned_bank(learner):
    proposals = []
    for predictor in learner.learner.ranked()[:2]:
        model = PlanningModel(predictor, learner.learner)
        policy = aligned_plan(model)
        proposals.append((policy, model.forecast(policy)))
    eligible = [proposal for proposal in proposals if proposal[1]["gain"] > MIN_PROPOSED_GAIN]
    chosen, _ = max(eligible or proposals, key=lambda proposal: (proposal[1]["lower"], proposal[1]["gain"]))
    compact = PlanningModel(learner.learner.models[0], learner.learner)
    return {"history": chosen, **{f"support_{penalty:g}": aligned_plan(compact, penalty)
                                for penalty in (0.25, 1.0, 2.0)}}


def fit(environment, seed, exploration):
    learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
    baseline = episode(environment, SCHEDULE.initial, learner.reference)
    learner.learner.fallback_returns.append(baseline.returned)
    if exploration == "multiscale":
        explorer = MultiscaleExplorer(learner.active_actions, seed, environment.interface.horizon)
    else:
        explorer = Explorer(learner.active_actions, seed, reward_guided=True)
    end = environment.spent + SCHEDULE.fit
    goals, first = 0, None
    while environment.spent < end:
        if exploration == "multiscale":
            explorer.reset()
        observed = episode(environment, end, explore=explorer)
        learner.learner.learn(observed.observation, observed.trace)
        count = sum(outcome.reward > 0 for _, _, outcome in observed.trace)
        goals += count
        if count and first is None:
            first = environment.spent
    return learner, dict(goals=goals, first_goal=first, visited=len(explorer.states), fit_steps=environment.spent)


def case(family, draw, exploration):
    seed = f"wide-transfer-development:{family}:{draw}"
    environment = ExternalEpisodes(family, "stationary", 0, f"fit:{seed}")
    try:
        learner, discovery = fit(environment, f"explore:{seed}", exploration)
        baseline = FAMILIES[family].baseline
        ceiling, _ = oracle(family, "stationary")
        for objective in OBJECTIVES:
            candidates = bank(learner)[0] if objective == "discounted" else aligned_bank(learner)
            scorer = ExternalEpisodes(family, "stationary", 0, f"screen-audit:{seed}")
            try:
                name, _ = select(scorer, candidates, SCHEDULE.screen)
                reference = Controller(Representation(), scorer.interface.fallback)
                proof = audit(scorer, candidates[name], reference, SCHEDULE.initial - discovery["fit_steps"],
                              SCHEDULE.reference_trials, attempt=1)
                if environment.blocked or scorer.blocked:
                    raise ValueError("the development learner attempted an illegal action")
            finally:
                scorer.close()
            evaluations = {key: score_policy(family, "stationary", f"development:{seed}", policy.record())
                           for key, policy in candidates.items()}
            strongest = max(evaluations, key=lambda key: evaluations[key]["rank"])
            selected = evaluations[name]["validation"]
            yield dict(family=family, draw=draw, exploration=exploration, objective=objective, **discovery,
                       selected=name, selected_value=selected, ranked_value=evaluations[strongest]["validation"],
                       gain_fraction=(selected - baseline) / (ceiling - baseline),
                       certified=proof["bound"] > 0, audit_trials=len(proof["returns"]),
                       audit_guard=proof["alarm"] is not None, proof=proof["bound"])
    finally:
        environment.close()


def study(families, output):
    verify()
    cases = [row for family, draw, exploration in product(families, DRAW_IDS, EXPLORERS)
             for row in case(family, draw, exploration)]
    summary = []
    for family, exploration, objective in product(families, EXPLORERS, OBJECTIVES):
        rows = [row for row in cases if (row["family"], row["exploration"], row["objective"]) ==
                (family, exploration, objective)]
        summary.append(dict(family=family, exploration=exploration, objective=objective, draws=len(rows),
                            discovery=mean(row["goals"] > 0 for row in rows),
                            states=mean(row["visited"] for row in rows),
                            candidate=mean(row["ranked_value"] for row in rows),
                            selected=mean(row["selected_value"] for row in rows),
                            gain_fraction=mean(row["gain_fraction"] for row in rows),
                            certified=sum(row["certified"] for row in rows),
                            guard_rejections=sum(row["audit_guard"] for row in rows),
                            audited_trials=mean(row["audit_trials"] for row in rows)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "development.csv", summary)
    write_csv(output / "draws.csv", cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    study([arguments.family] if arguments.family else tuple(FAMILIES), arguments.output)

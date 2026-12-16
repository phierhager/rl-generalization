"""Test whether checked local writes support unseen sequential decisions."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.completion_structure import learn
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.learned_readout_memory_development import DESIGNS, native, raw
from wide_transfer.neighbour_value_development import make, observations, training
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import PublicVector, assess
from wide_transfer.structured_decisions import build_bank, screen
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("ordinary_bank", "local_completion", "composed_completion", "screened_bank")
DRAWS = range(1062100, 1062108)
SHARDS = 4
ENGINEERING = 1062160


class CompletionPolicy(Controller):
    def __init__(self, model, actions, fallback, plan):
        super().__init__(Representation(), fallback)
        self.model, self.actions, self.plan = model, actions, plan
        self.visible = [*model.atoms, *(first for _, first, _ in model.groups), *(other for _, _, other in model.groups)]

    def action(self, context, remaining, abort=False):
        if abort or remaining <= 1 or not isinstance(context[0], PublicVector):
            return self.fallback
        values = raw(context[0])
        if not np.isin(values[self.visible], (0, 1)).all():
            return self.fallback
        state = self.model.state(values)
        if self.plan:
            value, command = self.model.best(state, remaining - 1)
            return self.actions[command] if value > 0 else self.fallback
        choices = [(self.model.effects(state, 1 << index)[1].bit_count(), index)
                   for index in range(len(self.actions)) if not state[0] & (1 << index)]
        return self.actions[max(choices)[1]] if choices else self.fallback


def specificity(model, trials, seen, fallback):
    if model is None:
        return None, None
    novel, commands = 0, 0
    for trial in trials:
        observation = trial.observation
        for _, action, result in trial.trace:
            if action != fallback and isinstance(observation, PublicVector):
                commands += 1
                novel += (model.state(raw(observation)), action) not in seen
            observation = result.observation
    return novel, commands


def case(family, regime, draw):
    seed = f"completion-structure:{family}:{draw}"
    fit, actions, paid_loss = training(family, regime, seed)
    actions = tuple(sorted(actions))
    interface = fit.state.interface
    floor = interface.fixed_retreat
    archive = observations(fit.trials, actions, floor)
    model, diagnostics = learn(archive, actions)
    ordinary = build_bank(fit)
    retreat = DeadlineController(Controller(Representation(), interface.fallback))
    seen = set() if model is None else {(model.state(frame), command)
                                       for frame, command in zip(archive.before, archive.commands, strict=True)}
    local, composed = (retreat, retreat) if model is None else tuple(
        DeadlineController(CompletionPolicy(model, actions, interface.fallback, planning)) for planning in (False, True))

    def select(tag, bank):
        source = native(family, regime, f"{tag}:{seed}")
        try:
            choice, _ = screen(CheckedTrials(source), bank, BUDGET.screen, BUDGET)
            if source.blocked:
                raise ValueError("a screening arm left the protected action catalogue")
            return choice
        finally:
            source.close()

    initial = select("matched-screen", ordinary)
    with_model = dict(ordinary, completion=composed) if model is not None else ordinary
    selected = select("matched-screen", with_model) if model is not None else initial
    compared = ordinary[initial], local, composed, with_model[selected]
    identity = probe_digest(fit.trials)
    for arm, policy in zip(ARMS, compared, strict=True):
        value, commands, approved, trials = assess(make, family, regime, seed, policy)
        unseen, steps = specificity(model, trials, seen, interface.fallback)
        yield dict(family=family, regime=regime, draw=draw, arm=arm, source=identity, fit_interactions=BUDGET.fit,
                   offered=model is not None, atoms=diagnostics.get("atoms", 0), groups=diagnostics.get("groups", 0),
                   response_loss=diagnostics.get("response_loss"), composition_selected=selected == "completion",
                   reward_rules=diagnostics.get("reward_rules"), turn=diagnostics.get("turn"),
                   completion_weight=diagnostics.get("completion_weight"), exploration_paid_loss=paid_loss,
                   approved=approved, actual=value, released=value if approved else floor, commands=commands,
                   unseen_commands=unseen, composition_commands=steps)


def study(family, shard, output, smoke):
    DESIGNS[family].lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    laws = ("stationary",) if smoke else REGIMES
    rows = [row for draw, law in product(draws, laws) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=DESIGNS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

"""Compare protected temporal interventions for discovering sparse terminal goals."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer.coherent_program_development import Program
from wide_transfer.core import episode, select
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import assess, expose_public
from wide_transfer.replanning_fit import ReplanningFit
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.temporal_transfer_development import probe_digest
from wide_transfer.terminal_feedback_development import REGIMES, WORLDS, TerminalFeedback, episodes, fit_dynamics, fit_goal
from wide_transfer.transport_learner import CheckedTrials


FAMILIES = ("quadruple_tank", "procedural_lqr", "reacher")
ARMS = ("ordinary", "shuffled", "blocks", "persistent")
DRAWS = range(1063000, 1063008)
ENGINEERING, SHARDS, COMMON = 1063060, 4, 4096
ROUNDING_TOLERANCE = 1e-9


def programs(actions, length, seed):
    selection = Random(f"commands:{seed}")
    permutation = Random(f"ordering:{seed}")
    commands = list(actions)
    while True:
        selection.shuffle(commands)
        for first, second in zip(commands, (*commands[1:], commands[0]), strict=True):
            contiguous = (first,) * (length // 2) + (second,) * (length - length // 2)
            shuffled = list(contiguous)
            permutation.shuffle(shuffled)
            yield {"shuffled": tuple(shuffled), "blocks": contiguous, "persistent": (first,) * length}


def extend(world, fit, actions, arm, seed):
    if arm == "ordinary":
        fit.advance(world, BUDGET.fit, BUDGET.fit - world.spent)
        return
    interface = world.interface
    options = programs(actions, interface.horizon - 1, seed)
    while world.spent < BUDGET.fit:
        policy = Program(next(options)[arm], interface.fallback)
        trial = episode(world, BUDGET.fit, policy)
        if trial.trace:
            learn_trial(fit, trial, interface.fallback)
        else:
            fit.learn(trial)


def proposals(fit, interface, actions):
    bank = build_bank(fit)
    transitions, terminals, _ = episodes(fit.trials, {command: index for index, command in enumerate(actions)})
    floor = interface.fixed_retreat
    terminals = [(index, observed, floor if abs(payout - floor) <= ROUNDING_TOLERANCE else payout)
                 for index, observed, payout in terminals]
    snapshot = np.asarray([before for _, before, _, _ in transitions])
    goal = model = None
    if snapshot.ndim == 2 and 0 < snapshot.shape[1] <= 64:
        low, center, high = np.quantile(snapshot, (.10, .50, .90), axis=0)
        scale = np.maximum(high - low, .01)
        goal = fit_goal(terminals, center, scale, floor)
        if goal is not None:
            model = fit_dynamics(transitions, actions, center, scale, goal)
    if model is not None:
        policy = TerminalFeedback(interface, model, goal, center, scale, goal.center, True)
        bank["terminal_goal"] = DeadlineController(policy)

    observed = {}
    for trial in fit.trials:
        if trial.returned <= floor + ROUNDING_TOLERANCE:
            continue
        commands = tuple(command for _, command, _ in trial.trace if command in actions)[:interface.horizon - 1]
        if commands:
            sequence = commands + (commands[-1],) * (interface.horizon - 1 - len(commands))
            observed.setdefault(sequence, []).append(trial.returned)
    ranked = sorted(observed, key=lambda path: (mean(observed[path]), len(observed[path]), path), reverse=True)
    bank.update({f"observed_program_{index}": DeadlineController(Program(path, interface.fallback))
                 for index, path in enumerate(ranked[:2])})
    return bank, terminals, goal, model


def case(family, regime, draw):
    make = WORLDS[family]
    seed = f"terminal-excitation:{family}:{draw}"
    shared = None
    for arm in ARMS:
        source = expose_public(make(family, regime, 0, f"training:{seed}"))
        ledger = PayoffObserver(source)
        try:
            world = CheckedTrials(source)
            interface = world.interface
            actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
            fit = ReplanningFit(interface, f"learner:{seed}", ledger.floor, previous={}, archives={})
            fit.advance(world, COMMON, COMMON)
            identity = probe_digest(fit.trials)
            if shared is not None and shared != identity:
                raise ValueError("the exploration comparison used different initial evidence")
            shared = identity
            first_size = len(fit.trials)
            extend(world, fit, actions, arm, seed)
            bank, terminals, goal, model = proposals(fit, interface, actions)
            if world.spent != BUDGET.fit or source.blocked:
                raise ValueError("the comparison left its protected command catalogue or budget")
        finally:
            source.close()

        screening = expose_public(make(family, regime, 0, f"screening:{seed}"))
        try:
            selected, _ = select(CheckedTrials(screening), bank, BUDGET.screen)
            if screening.blocked:
                raise ValueError("the candidate screen used an unavailable command")
        finally:
            screening.close()
        value, _, certified, assessed = assess(make, family, regime, seed, bank[selected])
        yield dict(family=family, regime=regime, draw=draw, arm=arm, common_hash=shared, spent=BUDGET.fit,
                   later_episodes=len(fit.trials) - first_size,
                   later_successes=sum(trial.returned > ledger.floor + ROUNDING_TOLERANCE for trial in fit.trials[first_size:]),
                   terminal_count=len(terminals), goal_identified=goal is not None, goal_offered=model is not None,
                   selection=selected, certified=certified, value=value, released=value if certified else ledger.floor,
                   paid_loss=any(item.reward < ledger.floor for item in ledger.paid),
                   assessed_loss=any(trial.returned < ledger.floor for trial in assessed))


def study(family, shard, output, smoke):
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    regimes = ("objective",) if smoke else REGIMES
    rows = [row for draw, regime in product(draws, regimes) for row in case(family, regime, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)

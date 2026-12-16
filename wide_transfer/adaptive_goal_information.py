"""Measure when the registered goal laws first permit different public evidence."""

import argparse
from functools import cache
from math import ceil, log, log1p
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.adaptive_novel_panel import FAMILIES, NativeEpisodes, WITNESSES, lock
from wide_transfer.adaptive_panel_gantry import FALL
from wide_transfer.adaptive_panel_maintenance import ACTIONS, DAMAGE, HORIZON, MaintenanceWitness, transition, won
from wide_transfer.adaptive_panel_yacht import CATEGORIES
from wide_transfer.transport_learner import CheckedTrials


MAINTENANCE = "latent_asset_maintenance"
EARLIEST = {MAINTENANCE: HORIZON - 1, "open_spiel_yacht": 2 * CATEGORIES, "flexible_payload_gantry": FALL + 1}
DRAWS = range(1070100, 1070356)
ARMS = ("stationary_value", "changed_value", "distinguishing_outcome")
ORDER = {"stationary_value": (0, 2), "changed_value": (1, 0), "distinguishing_outcome": (2, 1)}


def outcomes(state):
    original, changed = (int(won(state, law)) for law in ("stationary", "objective"))
    return original, changed, original - changed


@cache
def optimal(remaining, state, arm):
    if not remaining or state[0] >= DAMAGE:
        return outcomes(state)
    choices = (after_command(remaining, state, arm, action) for action in ACTIONS)
    return max(choices, key=lambda values: tuple(values[index] for index in ORDER[arm]))


@cache
def after_command(remaining, state, arm, action):
    follow = [(probability, optimal(remaining - 1, after, arm)) for after, probability in transition(state, action, "stationary")]
    return tuple(sum(probability * values[index] for probability, values in follow) for index in range(3))


def full_information(arm):
    states = ((.75, (0, 0, 2, 0)), (.25, (1, 0, 2, 0)))
    return tuple(sum(probability * optimal(HORIZON - 1, state, arm)[i] for probability, state in states) for i in range(3))


class OutcomeProbe(MaintenanceWitness):
    def action(self):
        super().action()
        self.last = max(ACTIONS, key=lambda action: sum(probability * after_command(self.task.left, state,
                        "distinguishing_outcome", action)[2] for state, probability in self.prior))
        return self.last


def pair(family, arm, draw):
    seed = f"goal-identifiability:{family}:{draw}"
    nominal = NativeEpisodes(family, "stationary", 0, seed)
    changed = NativeEpisodes(family, "objective", 0, seed)
    try:
        source, edited = CheckedTrials(nominal), CheckedTrials(changed)
        policy = (OutcomeProbe(nominal.task, "stationary") if arm == "distinguishing_outcome" else
                  WITNESSES[family](nominal.task, "stationary" if arm == "stationary_value" else "objective"))
        if source.reset() != edited.reset():
            raise ValueError("the twin episodes began with different public evidence")
        for step in range(1, FAMILIES[family].horizon):
            action = policy.action()
            _, left = source.step(action)
            _, right = edited.step(action)
            if left.observation != right.observation or left.done != right.done:
                raise ValueError("the goal change altered transition evidence")
            if left.done:
                break
            if left.reward != right.reward:
                raise ValueError("the goal laws disagreed before terminal payment")
        if not left.done or nominal.blocked or changed.blocked:
            raise ValueError("the paired objective study left the registered envelope")
        return dict(family=family, draw=draw, arm=arm, step=step, nominal=left.reward, objective=right.reward,
                    distinguishes=left.reward != right.reward)
    finally:
        nominal.close()
        changed.close()


def study(family, output):
    seal = lock()
    output.mkdir(parents=True, exist_ok=True)
    arms = ARMS if family == MAINTENANCE else ARMS[:2]
    rows = [pair(family, arm, draw) for arm in arms for draw in DRAWS]
    earliest = EARLIEST[family]
    if any(row["distinguishes"] and row["step"] < earliest for row in rows):
        raise ValueError("the registered goal discrepancy arrived early")
    write_csv(output / "draws.csv", rows)
    attempts = None
    if family == MAINTENANCE:
        optimum = full_information("distinguishing_outcome")[2]
        if not 0. < optimum < 1.:
            raise ValueError("the registered distinction frontier should be nontrivial")
        attempts = ceil(log(.05) / log1p(-optimum))
    cells = []
    for arm in arms:
        best_original, best_changed, best_distinction = full_information(arm) if family == MAINTENANCE else (None, None, None)
        group = [row for row in rows if row["arm"] == arm]
        times = [r["step"] for r in group if r["distinguishes"]]
        cells.append(dict(family=family, arm=arm, draws=len(group), paid_stationary=mean(r["nominal"] for r in group),
                          paid_objective=mean(r["objective"] for r in group), distinct_public=len(times),
                          first_observed_discrepancy=min(times, default=None), mean_discrepancy_step=mean(times) if times else None,
                          nominal_full_state=best_original, objective_full_state=best_changed,
                          distinct_full_state=best_distinction, earliest_distinction_bound=earliest,
                          minimum_attempts_at_five_percent_overlap=attempts, lock=seal))
    write_csv(output / "cells.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WITNESSES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

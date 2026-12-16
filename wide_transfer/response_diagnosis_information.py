"""Bound diagnosis under delayed measurements and an indistinguishable goal edit."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import response_generalization_panel as design
from wide_transfer.response_panel_diagnosis import Diagnosis, DiagnosisWitness, FAULTS, PAYOUT_RELIABILITY, TESTS


FAMILY = "delayed_diagnosis"
DRAWS = range(1070200, 1070456)
DEADLINES = (2, 5, 11, 19, 27)


def parity_rank(tests):
    basis = {}
    for test in tests:
        pivot = test
        while pivot and pivot.bit_length() in basis:
            pivot ^= basis[pivot.bit_length()]
        if pivot:
            basis[pivot.bit_length()] = pivot
    return len(basis)


def case(draw, deadline):
    seed = f"public-diagnosis-evidence:{draw}"
    change = Random(f"goal-edit:{seed}").randint(1, deadline + 1)
    spec = design.FAMILIES[FAMILY]
    nominal, edited = (Diagnosis(Random(seed), spec) for _ in range(2))
    assert nominal.reset("stationary", False) == edited.reset("objective", False)
    witness = DiagnosisWitness(nominal, "stationary")
    tests = set()
    known = robust = pending = rank = None
    for step in range(1, spec.horizon):
        clock, _, _, *readings = nominal.public
        tests.update(test for test, reading in zip(TESTS, readings, strict=True) if reading != -1)
        chosen = witness.action()
        if clock == deadline:
            posterior = witness.belief
            known = float(posterior.max())
            robust = float(max(posterior[z] + posterior[z ^ 5] for z in FAULTS) / 2)
            rank, pending = parity_rank(sorted(tests)), len(nominal.waiting)
            if known > (2 ** rank) / len(FAULTS) + 1e-12 or robust > .5 + 1e-12:
                raise ValueError("public odds exceeded the information bound")
            chosen = 8 + int(posterior.argmax())
        token_a, reward_a, done_a = nominal.step(chosen, "stationary", True)
        token_b, reward_b, done_b = edited.step(chosen, "objective", step >= change)
        if token_a != token_b or done_a != done_b or nominal.public != edited.public:
            raise ValueError("the objective edit changed a pre-payout public transition")
        if done_a:
            break
        if reward_a != reward_b:
            raise ValueError("the objective became visible before the irrevocable outcome")
    if not done_a or known is None or reward_a > spec.baseline and reward_b > spec.baseline:
        raise ValueError("a paired diagnosis violated its commitment or disjoint payoff conditions")
    tests.update(test for test, reading in zip(TESTS, nominal.readings, strict=True) if reading != -1)
    witness.action()
    return dict(draw=draw, deadline=deadline, edit=change, first_difference=step if reward_a != reward_b else None,
                nominal=reward_a, edited=reward_b, rank=rank, rank_after=parity_rank(sorted(tests)), pending=pending,
                known_success=known, robust_success=robust, known_after=float(witness.belief.max()))


def study(output):
    seal = design.lock()
    rows, cells = [], []
    floor = design.FAMILIES[FAMILY].baseline
    width = (1. - floor) * PAYOUT_RELIABILITY
    for deadline in DEADLINES:
        cohort = [case(draw, deadline) for draw in DRAWS]
        rows.extend(cohort)
        cells.append(dict(deadline=deadline, n=len(cohort), mean_rank=mean(row["rank"] for row in cohort),
                          mean_rank_after=mean(row["rank_after"] for row in cohort), mean_pending=mean(row["pending"] for row in cohort),
                          separated=sum(row["first_difference"] is not None for row in cohort),
                          nominal_paid=mean(row["nominal"] for row in cohort), edited_paid=mean(row["edited"] for row in cohort),
                          known_goal=floor + width * mean(row["known_success"] for row in cohort),
                          uncertain_goal=floor + width * mean(row["robust_success"] for row in cohort),
                          known_late=floor + width * mean(row["known_after"] for row in cohort), lock=seal))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "cells.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

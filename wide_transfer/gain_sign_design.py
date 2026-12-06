"""Choose protected experiments that separate decision-relevant model pairs."""

import argparse
from itertools import combinations
from math import inf, log, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median

import numpy as np
from scipy.optimize import linprog

from confirmatory.study import write_csv
from online_study.learning import Controller
from wide_transfer.probe_evidence import BASELINE, CAP, HORIZON, Constant, confirm, information_rate, observation
from wide_transfer.probe_evidence import outcome_law, return_value
from wide_transfer.stale_evidence import matched_rows


MODELS = ("stationary", "dynamics", "objective")
OUTSIDE = "unmodeled"
METHODS = ("selected", "margin", "paired", "minimax")


def hellinger(one, other):
    return max(0.0, 1 - sum(sqrt(weight * other.get(outcome, 0.0)) for outcome, weight in one.items()))


def maximin(laws, signs):
    """Spend the interaction budget on the least distinguishable relevant pair."""
    names = tuple(laws)
    pairs = [(left, right) for left, right in combinations(MODELS, 2) if signs[left] != signs[right]]
    if not pairs:
        return {names[0]: 1.0}, None
    costs = [max(sum(duration * weight for (_, duration), weight in laws[name][mode].items())
                 for mode in MODELS) for name in names]
    constraints = [[-hellinger(laws[name][left], laws[name][right]) / cost
                    for name, cost in zip(names, costs, strict=True)] + [1.0] for left, right in pairs]
    result = linprog([0] * len(names) + [-1], A_ub=constraints, b_ub=[0] * len(pairs),
                     A_eq=[[1] * len(names) + [0]], b_eq=[1], bounds=(0, None), method="highs")
    if not result.success:
        raise ValueError(f"the protected probe design could not be solved: {result.message}")
    episode_weights = np.maximum(0, result.x[:-1]) / costs
    episode_weights /= episode_weights.sum()
    return dict(zip(names, map(float, episode_weights), strict=True)), float(result.x[-1])


def infer(laws, mixture, signs, truth, rng, cap=CAP):
    log_weights = {mode: 0.0 for mode in MODELS}
    remaining = set(MODELS)
    threshold = -log(0.025 / (len(MODELS) - 1))
    clock = 0
    probes = tuple(mixture)
    while True:
        plausible = {signs[mode] for mode in remaining}
        if not plausible:
            return "unsupported", clock
        if len(plausible) == 1:
            return ("gain" if plausible.pop() else "no_gain"), clock
        if clock + HORIZON + 1 > cap:
            return "ambiguous", clock
        experiment = rng.choices(probes, tuple(mixture.values()), k=1)[0]
        outcome = observation(rng, laws[experiment][truth])
        clock += outcome[1]
        for mode, value in log_weights.items():
            likelihood = laws[experiment][mode].get(outcome, 0.0)
            log_weights[mode] = value + log(likelihood) if likelihood else -inf
        best = max(log_weights.values())
        remaining.intersection_update(mode for mode, value in log_weights.items()
                                      if value != -inf and best - value <= threshold)


def analyze(pairs):
    rows = []
    for draw, pair in sorted(pairs.items()):
        saved = pair["stationary"]["learner"]
        initial = saved["cycles"][0]
        bank = {name: Controller.restore(saved["records"][key], HORIZON) for name, key in initial["bank"].items()}
        bank.update(native0=Constant(0), native1=Constant(1))
        target = initial["selected"]
        laws = {name: {truth: outcome_law(policy, truth) for truth in (*MODELS, OUTSIDE)}
                for name, policy in bank.items()}
        gains = {mode: return_value(laws[target][mode]) - BASELINE for mode in (*MODELS, OUTSIDE)}
        signs = {mode: gain > 1e-12 for mode, gain in gains.items()}
        strongest = max(laws, key=lambda name: abs(return_value(laws[name]["stationary"]) - BASELINE))
        paired = max(laws, key=lambda name: information_rate(laws[name]["stationary"], laws[name]["objective"]))
        robust, rate = maximin(laws, signs)
        methods = dict(selected={target: 1.0}, margin={strongest: 1.0}, paired={paired: 1.0}, minimax=robust)
        for method, weights in methods.items():
            for truth in (*MODELS, OUTSIDE):
                classification, spent = infer(laws, weights, signs, truth, Random(f"gain-design:{draw}:{truth}"))
                accepted = False
                if classification == "gain":
                    independent = Random(f"gain-design-confirm:{draw}:{truth}")
                    accepted, _ = confirm(laws[target][truth], independent, spent, CAP)
                expected = "gain" if signs[truth] else "no_gain"
                rows.append(dict(draw=draw, method=method, truth=truth, diagnosis=classification,
                                 reliable_sign=classification == expected, spent=spent,
                                 false_gain=classification == "gain" and not signs[truth],
                                 certified=accepted, harmful=accepted and gains[truth] < -1e-12,
                                 gain=gains[truth] if accepted else 0, minimax_rate=rate))
    return rows


def report(directory, output):
    rows = analyze(matched_rows(directory))
    summary = []
    for method in METHODS:
        for truth in (*MODELS, OUTSIDE):
            group = [row for row in rows if row["method"] == method and row["truth"] == truth]
            verified = [row for row in group if row["reliable_sign"]]
            summary.append(dict(method=method, truth=truth, draws=len(group), correct=len(verified),
                                median_correct_interactions=median(row["spent"] for row in verified) if verified else None,
                                false_gain=sum(row["false_gain"] for row in group),
                                ambiguous=sum(row["diagnosis"] == "ambiguous" for row in group),
                                unsupported=sum(row["diagnosis"] == "unsupported" for row in group),
                                certified=sum(row["certified"] for row in group), harmful=sum(row["harmful"] for row in group),
                                mean_gain=mean(row["gain"] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "gain-design.csv", summary)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output)

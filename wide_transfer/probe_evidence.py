"""Compare how much protected interaction is needed to distinguish gain signs."""

import argparse
from collections import Counter
from dataclasses import dataclass
from math import inf, log
from pathlib import Path
from random import Random
from statistics import mean, median

from confirmatory.study import write_csv
from online_split_audit import log_evidence
from online_study.learning import Controller, Representation
from online_study.worlds import Outcome
from wide_transfer.panel import FALLBACK, FAMILIES, kuhn_after, kuhn_info, kuhn_initials, kuhn_terminal
from wide_transfer.stale_evidence import matched_rows


BASELINE = FAMILIES["kuhn"].baseline
HORIZON = FAMILIES["kuhn"].horizon
CAP = 512
LOG_THRESHOLD = -log(0.025)
SELECTORS = ("original", "margin", "information", "retreat")
LAWS = ("stationary", "objective", "unmodeled")


@dataclass(frozen=True)
class Constant:
    token: int
    representation = Representation()

    def action(self, context, remaining, abort=False):
        return FALLBACK if abort else self.token

    def contradiction(self, context, action, outcome):
        return False


def outcome_law(controller, mode):
    """Enumerate rewards of one fixed protected trial under the stated law."""
    law = Counter()
    active = mode in ("objective", "dynamics")

    def add(reward, duration, weight):
        law[reward, duration] += weight

    def visit(state, context, step, mass, alarm=False):
        action = controller.action(context, HORIZON - step + 1, alarm)
        if action == FALLBACK:
            add(BASELINE, step + 1, mass)
            return
        for probability, successor in kuhn_after(state, action, mode, active):
            weight = mass * probability
            if successor.is_terminal():
                win = 0.45 if mode == "unmodeled" else kuhn_terminal(successor, mode, active)
                add(0.0, step + 1, weight * (1 - win))
                add(1.0, step + 1, weight * win)
            else:
                observation = kuhn_info(successor, mode, active)
                failed = alarm or controller.contradiction(context, action, Outcome(observation, 0.0, 0, False))
                following = controller.representation.advance(context, action, observation)
                visit(successor, following, step + 1, weight, failed)

    for mass, state in kuhn_initials():
        visit(state, controller.representation.start(kuhn_info(state, mode, active)), 1, mass)
    if abs(sum(law.values()) - 1) > 1e-12:
        raise ValueError("the protected trial probabilities must sum to one")
    return {outcome: probability for outcome, probability in law.items() if probability > 0}


def divergence(one, other):
    return sum(weight * log(weight / other.get(outcome, 0)) if other.get(outcome, 0) > 0 else inf
               for outcome, weight in one.items())


def return_value(law):
    return sum(probability * reward for (reward, _), probability in law.items())


def information_rate(one, other):
    cost = sum(duration * probability for (_, duration), probability in one.items())
    return min(divergence(one, other), divergence(other, one)) / cost


def observation(rng, distribution):
    choices = tuple(distribution)
    return rng.choices(choices, tuple(distribution.values()), k=1)[0]


def classify(laws, truth, rng, cap):
    """Simple-law likelihood ratio. Valid when one of the two laws holds."""
    positive, negative = 0.0, 0.0
    clock = 0
    while clock + HORIZON + 1 <= cap:
        outcome = observation(rng, laws[truth])
        clock += outcome[1]
        plus, minus = laws["stationary"].get(outcome, 0.0), laws["objective"].get(outcome, 0.0)
        positive = positive + log(plus) if plus > 0 else -inf
        negative = negative + log(minus) if minus > 0 else -inf
        if positive == negative == -inf:
            return "both_excluded", clock
        if positive - negative > LOG_THRESHOLD:
            return "stationary", clock
        if negative - positive > LOG_THRESHOLD:
            return "objective", clock
    return "ambiguous", clock


def confirm(distribution, rng, spent, cap):
    """Use a fresh direct gain test outside the simple-law likelihood model."""
    feedback = []
    while spent + HORIZON + 1 <= cap:
        reward, cost = observation(rng, distribution)
        spent += cost
        feedback.append(reward)
        if log_evidence(feedback, BASELINE) > LOG_THRESHOLD:
            return True, spent
        if log_evidence([1 - value for value in feedback], 1 - BASELINE) > LOG_THRESHOLD:
            break
    return False, spent


def analyze(pairs):
    rows = []
    for draw, pair in sorted(pairs.items()):
        saved = pair["stationary"]["learner"]
        first = saved["cycles"][0]
        bank = {name: Controller.restore(saved["records"][key], HORIZON) for name, key in first["bank"].items()}
        bank.update(native0=Constant(0), native1=Constant(1), retreat=Constant(FALLBACK))
        target = first["selected"]
        laws = {name: {truth: outcome_law(policy, truth) for truth in LAWS} for name, policy in bank.items()}
        rate = {name: information_rate(law["stationary"], law["objective"]) for name, law in laws.items()}
        margin = {name: abs(return_value(law["stationary"]) - BASELINE) for name, law in laws.items()}
        choices = dict(original=target, margin=max(margin, key=margin.get),
                       information=max(rate, key=rate.get), retreat="retreat")
        for method, name in choices.items():
            for truth in LAWS:
                classification, spent = classify(laws[name], truth, Random(f"protected:{draw}:{truth}"), CAP)
                accepted = False
                finish = spent
                if classification == "stationary":
                    independent = Random(f"confirmation:{draw}:{truth}")
                    accepted, finish = confirm(laws[target][truth], independent, spent, CAP)
                gain = return_value(laws[target][truth]) - BASELINE
                rows.append(dict(draw=draw, method=method, probe=name, truth=truth, diagnosis=classification,
                                 correct=classification == truth, diagnosis_cost=spent, confirmation_cost=finish,
                                 certified=accepted, harmful=accepted and gain < -1e-12, gain=gain if accepted else 0))
    return rows


def report(directory, output):
    rows = analyze(matched_rows(directory))
    summary = []
    for method in SELECTORS:
        for truth in LAWS:
            group = [row for row in rows if row["method"] == method and row["truth"] == truth]
            correct = [row for row in group if row["correct"]]
            summary.append(dict(method=method, truth=truth, draws=len(group), correct=len(correct),
                                ambiguous=sum(row["diagnosis"] == "ambiguous" for row in group),
                                detects_mismatch=sum(row["diagnosis"] == "both_excluded" for row in group),
                                favorable=sum(row["diagnosis"] == "stationary" for row in group),
                                median_correct_interactions=median(row["diagnosis_cost"] for row in correct)
                                if correct else None,
                                certified=sum(row["certified"] for row in group), harmful=sum(row["harmful"] for row in group),
                                mean_gain=mean(row["gain"] for row in group)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "diagnostics.csv", summary)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.input, args.output)

"""Compute the attainable release frontier when a diagnosis can first cause harm."""

import argparse
from dataclasses import dataclass
from itertools import product
from math import isclose
from pathlib import Path

from scipy.optimize import linprog

from confirmatory.study import write_csv


SAFE_SIGNALS = (0.0, 0.01, 0.05, 0.10)
PROBE_HAZARDS = (0.0, 0.01, 0.05)
BUDGETS = (8, 32, 128, 256)
HARM_LIMIT = 0.05


@dataclass(frozen=True)
class Rule:
    probes: int
    release_if_ambiguous: bool
    improving_release: float
    probe_harm: float
    harmful_release: float

    @property
    def harm(self):
        return self.probe_harm + self.harmful_release


def stopping_rules(signal, hazard, limit):
    good_ambiguous = bad_ambiguous = 1.0
    harmed = 0.0
    for probes in range(limit + 1):
        yield Rule(probes, False, 1 - good_ambiguous, harmed, 0.0)
        yield Rule(probes, True, 1.0, harmed, bad_ambiguous)
        harmed += bad_ambiguous * hazard
        bad_ambiguous *= 1 - signal - hazard
        good_ambiguous *= 1 - signal


def optimum(rules, cap, require_conditional):
    # Every release in the harmful world is harmful in this model.
    eligible = [rule for rule in rules if not require_conditional or not rule.release_if_ambiguous]
    fit = linprog([-rule.improving_release for rule in eligible],
                  A_eq=[[1.0] * len(eligible)], b_eq=[1.0], A_ub=[[rule.harm for rule in eligible]], b_ub=[cap],
                  bounds=(0.0, 1.0), method="highs", options={"dual_feasibility_tolerance": 1e-10,
                                                              "primal_feasibility_tolerance": 1e-10})
    if not fit.success:
        raise ValueError(f"could not evaluate the harm-constrained probe rules: {fit.message}")
    used = [(float(weight), rule) for weight, rule in zip(fit.x, eligible, strict=True) if weight > 0]
    gain = sum(weight * rule.improving_release for weight, rule in used)
    probed_loss = sum(weight * rule.probe_harm for weight, rule in used)
    bad_releases = sum(weight * rule.harmful_release for weight, rule in used)
    if probed_loss + bad_releases > cap + 1e-8:
        raise ValueError("the optimum exceeded the joint harm allowance")
    return dict(gain=gain, probe_harm=probed_loss, harmful_release=bad_releases,
                any_harm=probed_loss + bad_releases, mixture=" ".join(
                    f"{rule.probes}/{int(rule.release_if_ambiguous)}/{weight:.12g}" for weight, rule in used))


def report(output):
    rows = []
    for signal, hazard, budget in product(SAFE_SIGNALS, PROBE_HAZARDS, BUDGETS):
        rules = list(stopping_rules(signal, hazard, budget))
        full = rules[-2]
        conditional = full.improving_release * (min(1.0, HARM_LIMIT / full.probe_harm) if full.probe_harm else 1.0)
        safe_separation_bound = min(1.0, HARM_LIMIT + full.improving_release)
        for both in (False, True):
            result = optimum(rules, HARM_LIMIT, both)
            if result["gain"] > safe_separation_bound + 1e-8:
                raise ValueError("the frontier exceeds the safe-separation bound")
            if both and not isclose(result["gain"], conditional, abs_tol=1e-8):
                raise ValueError("the threshold mixture and conditional frontier disagree")
            if hazard == 0 and not isclose(result["gain"], full.improving_release if both else safe_separation_bound,
                                           abs_tol=1e-8):
                raise ValueError("the protected revealing probe must attain the bound")
            rows.append(dict(safe_signal=signal, probe_hazard=hazard, budget=budget, conditional=both,
                             cap=HARM_LIMIT, bound=safe_separation_bound, **result))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "probe-harm-frontier.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)

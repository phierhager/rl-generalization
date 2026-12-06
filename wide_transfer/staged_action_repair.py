"""Compare fixed and sequential evidence allocation for action-response repair."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import typed_study
from wide_transfer.action_repair import (BUDGET, FAMILY_NAMES, MODES, TRIALS, RemappedPolicy, ResponseProbe,
                                         action_support, audit_value, case, distance, evaluator, match)
from wide_transfer.deployment_timing import verified_cases
from wide_transfer.study import optional_mean
from wide_transfer.typed_panel import FAMILIES, TypedEpisodes, oracle
from wide_transfer.typed_portfolio import restore


DRAWS = range(typed_study.DRAW_BASE + 16, typed_study.DRAW_BASE + 40)
TOLERANCE_DRAWS = range(typed_study.DRAW_BASE + 40, typed_study.DRAW_BASE + 64)
DOSES = (8, 24, 64)
INCUMBENT_ALLOWANCE = 1024
ARMS = ("retain", "remap", "staged", "incumbent_first")


def confirmed_map(old_fit, old_check, current_fit, current_check):
    mapping = match(old_fit, current_fit)
    if mapping != match(old_check, current_check) or all(old == new for old, new in mapping.items()):
        return None
    noise = mean(distance(old_fit[a], old_check[a]) for a in mapping)
    repair = mean(distance(old_fit[a], current_check[b]) for a, b in mapping.items())
    identity = mean(distance(old_fit[a], current_check[a]) for a in mapping)
    return mapping if repair <= max(0.0025, 2 * noise) and repair < 0.90 * identity else None


def tolerant_map(old_fit, old_check, current_fit, current_check):
    mapping = match(old_fit, current_fit)
    optimum = match(old_check, current_check)
    noise = mean(distance(old_fit[a], old_check[a]) for a in mapping)
    tolerance = max(0.0025, 2 * noise)
    repair = mean(distance(old_check[a], current_check[b]) for a, b in mapping.items())
    best = mean(distance(old_check[a], current_check[b]) for a, b in optimum.items())
    identity = mean(distance(old_check[a], current_check[a]) for a in mapping)
    return mapping if repair <= tolerance and repair - best <= noise and repair < 0.90 * identity else None


def sequential_proposal(family, regime, seed, used_actions, allowance, validate=confirmed_map):
    horizon = FAMILIES[family].horizon
    with ExitStack() as stack:
        worlds = []
        for label, law in (("old-fit", "stationary"), ("old-check", "stationary"),
                           ("new-fit", regime), ("new-check", regime)):
            world = TypedEpisodes(family, law, 0, f"{label}:{seed}")
            stack.callback(world.close)
            worlds.append(world)
        available = tuple(a for a in worlds[-1].interface.protected if a != worlds[-1].interface.fallback)
        experiments = [ResponseProbe(world, actions) for world, actions in
                       zip(worlds, (used_actions, used_actions, available, available), strict=True)]
        mapping, dose = None, 0
        for limit in DOSES:
            # A probe costs one reset and one action in each of the two current-law streams.
            if 4 * len(available) * limit + 128 + 4 * (horizon + 1) > allowance:
                break
            for experiment in experiments:
                experiment.add(limit - dose)
            dose = limit
            mapping = validate(*(experiment.profiles() for experiment in experiments))
            if mapping is not None:
                break
        return mapping, dose, sum(world.spent for world in worlds[2:]), sum(world.spent for world in worlds[:2])


def staged_case(family, regime, draw, record, incumbent_first, validate=confirmed_map):
    seed = f"action-remap:{family}:{draw}"
    policy = restore(record, FAMILIES[family].horizon)
    approved, spent, old_cost, dose, mapping, attempt = False, 0, 0, 0, None, 1
    if incumbent_first:
        approved, spent = audit_value(family, regime, f"incumbent:{seed}", policy, INCUMBENT_ALLOWANCE)
        attempt = 2
    if not approved:
        mapping, dose, cost, old_cost = sequential_proposal(family, regime, seed, sorted(action_support(record)),
                                                           BUDGET - spent, validate)
        spent += cost
        if mapping is not None:
            policy = RemappedPolicy(policy, mapping)
        approved, cost = audit_value(family, regime, f"fresh:{seed}", policy, BUDGET - spent, attempt)
        spent += cost
    value = evaluator(family, regime, seed, policy)
    reference = FAMILIES[family].baseline
    upper, _ = oracle(family, regime)
    return dict(draw=draw, family=family, regime=regime, arm="incumbent_first" if incumbent_first else "staged",
                changed=mapping is not None, estimate=value, gain=(value - reference) / (upper - reference)
                if approved else 0.0, approved=approved, harmful=approved and value < reference - 1e-12,
                protected_interactions=spent, old_probe_interactions=old_cost, trials_per_action=dose)


def report(family, directory, output, tolerance):
    rows = []
    draws = TOLERANCE_DRAWS if tolerance else DRAWS
    for item in verified_cases(typed_study, directory, (family,)):
        if item["regime"] != "stationary" or item["draw"] not in draws or item["learner"]["initial"] is None:
            continue
        saved = item["learner"]
        record = saved["records"][saved["initial"]]
        used = len(action_support(record))
        if not used:
            continue
        for regime in MODES:
            rows.extend(dict(row, old_probe_interactions=4 * TRIALS * used if row["arm"] == "remap" else 0,
                             trials_per_action=TRIALS if row["arm"] == "remap" else 0)
                        for row in case(family, regime, item["draw"], record))
            rows.extend(staged_case(family, regime, item["draw"], record, first) for first in (False, True))
            if tolerance:
                rows.append(dict(staged_case(family, regime, item["draw"], record, False, tolerant_map),
                                 arm="effect_tolerance"))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for regime in MODES:
        for arm in (*ARMS, "effect_tolerance") if tolerance else ARMS:
            group = [row for row in rows if row["regime"] == regime and row["arm"] == arm]
            summary.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                                remapped=sum(row["changed"] for row in group), approved=sum(row["approved"] for row in group),
                                harmful=sum(row["harmful"] for row in group),
                                gain=optional_mean([row["gain"] for row in group]),
                                interactions=optional_mean([row["protected_interactions"] for row in group]),
                                old_probe_interactions=optional_mean([row["old_probe_interactions"] for row in group])))
    write_csv(output / "staged.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILY_NAMES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tolerance", action="store_true")
    args = parser.parse_args()
    report(args.family, args.input, args.output, args.tolerance)

"""Prespecified frontier, prediction, and mechanism analyses."""

from collections import defaultdict

import numpy as np
from scipy.stats import beta, rankdata

from frontier import ALPHA, MIN_GAIN
from .benchmarks import FAMILIES, PUBLIC_COHORTS, PUBLIC_DEVELOPMENT
from .calibration import FEATURES
from .certificate_calibration import CENTERED, NATIVE, SCORES
from .learner import BUDGETS, METHODS
from .study import (HELDOUT_DRAWS, DIAGNOSTIC_DRAWS, checked_observations, file_hash, is_centered,
                    is_certificate, is_full, is_native, write_csv, write_json)


RISK_LIMIT = 0.05
MASS_WIN = 0.10
PREDICTOR_WIN = 0.10


def yes(value):
    return value is True or value == "True"


def average(rows, field):
    return float(np.mean([float(row[field]) for row in rows]))


def risk_interval(harmful, deployed, tail):
    if not deployed:
        return 0.0, 1.0
    low = beta.ppf(tail, harmful, deployed - harmful + 1) if harmful else 0.0
    high = beta.ppf(1 - tail, harmful + 1, deployed - harmful) if harmful < deployed else 1.0
    return float(low), float(high)


def mean_interval(values, lower, upper, tail):
    """One-sided empirical Bernstein bounds with the prespecified tail allocation."""
    n = len(values)
    if n < 2:
        return lower, upper
    log = np.log(2.0 / tail)
    variance = np.var(values, ddof=1)
    radius = np.sqrt(2 * variance * log / n) + 7 * (upper - lower) * log / (3 * (n - 1))
    center = np.mean(values)
    return float(max(lower, center - radius)), float(min(upper, center + radius))


def primary(rows):
    methods = (*METHODS, "error_budget_selector", "identified_gain", "identified_frontier")
    return [row for row in rows if row["method"] in methods and row["condition"] == "primary"]


def curve_table(rows, alpha=ALPHA, mass_ceiling=None):
    grouped = defaultdict(list)
    for row in primary(rows):
        grouped[row["family"], row["method"], float(row["budget"])].append(row)
    confirmatory_points = max(1, sum(family != "pendulum" and method != "behavior_cloning" and budget > 0
                                    for family, method, budget in grouped))
    risk_tail = alpha / (4 * confirmatory_points)
    mean_tail = alpha / (8 * confirmatory_points)
    curves = []
    for (family, method, budget), group in sorted(grouped.items()):
        deployments = sum(yes(row["deployed"]) for row in group)
        harm = sum(yes(row["harmful"]) for row in group)
        known_reference = budget == 0 or method == "behavior_cloning"
        row = dict(family=family, method=method, budget=budget, draws=len(group), deployed=deployments,
                   harmful=harm, deployment_rate=deployments / len(group),
                   conditional_harm=harm / deployments if deployments else None,
                   mean_gain=average(group, "gain"), mean_mass=average(group, "mass"))
        if family != "pendulum":
            gains = [float(item["gain"]) for item in group]
            masses = [float(item["mass"]) for item in group]
            risk_low, risk_high = risk_interval(harm, deployments, risk_tail)
            gain_low, gain_high = (0.0, 0.0) if known_reference else mean_interval(gains, -1.0, 1.0, mean_tail)
            upper_mass = 1.0 if mass_ceiling is None else mass_ceiling(family, budget)
            mass_low, mass_high = (0.0, 0.0) if known_reference else mean_interval(masses, 0.0, upper_mass, mean_tail)
            row.update(risk_low=risk_low, risk_high=risk_high, gain_low=gain_low, gain_high=gain_high,
                       mass_low=mass_low, mass_high=mass_high)
        curves.append(row)
    return curves


def qualify(harm, gain):
    return harm is not None and harm <= RISK_LIMIT and gain >= MIN_GAIN


def frontier_table(curves):
    grouped = defaultdict(list)
    for row in curves:
        grouped[row["family"], row["method"]].append(row)
    frontiers = []
    for (family, method), values in sorted(grouped.items()):
        eligible = [row for row in values if qualify(row["conditional_harm"], row["mean_gain"])]
        best = max(eligible, key=lambda row: row["mean_mass"], default=None)
        result = dict(family=family, method=method, frontier_mass=best["mean_mass"] if best else 0.0,
                      frontier_budget=best["budget"] if best else 0.0,
                      frontier_gain=best["mean_gain"] if best else 0.0,
                      frontier_deployments=best["deployed"] if best else 0)
        if family != "pendulum":
            proven = (row["mass_low"] for row in values if row["deployed"] and qualify(row["risk_high"], row["gain_low"]))
            possible = (row["mass_high"] for row in values if qualify(row["risk_low"], row["gain_high"]))
            result.update(frontier_low=max(proven, default=0.0), frontier_high=max(possible, default=0.0))
        frontiers.append(result)
    return frontiers


def predictor_tables(rows, frontiers, predictors=FEATURES):
    audit = [row for row in rows if row["method"] == "audit"]
    scores = []
    bins = []
    for family in FAMILIES:
        candidates = [row for row in audit if row["family"] == family]
        for name in predictors:
            for label, generator in ((name, "all"), (f"{name}_other_generator", "model"),
                                     (f"{name}_other_generator", "value")):
                subset = [row for row in candidates if row.get(f"{label}_risk", "") != ""
                          and (generator == "all" or row["generator"] == generator)]
                if not subset:
                    continue
                risks = np.array([float(row[f"{label}_risk"]) for row in subset])
                truth = np.array([float(row["raw_gain"]) < 0 for row in subset])
                harmful = int(truth.sum())
                safe = len(truth) - harmful
                auc = None
                if harmful and safe:
                    ranks = rankdata(risks)
                    auc = float((ranks[truth].sum() - harmful * (harmful + 1) / 2) / (harmful * safe))
                scores.append(dict(family=family, predictor=name, evaluated_generator=generator,
                                   candidates=len(subset), brier=float(np.mean((truth - risks) ** 2)),
                                   observed_harm=float(np.mean(truth)), predicted_harm=float(np.mean(risks)),
                                   harm_auc=auc))
                for index in range(5):
                    mask = np.minimum((5 * risks).astype(int), 4) == index
                    if mask.any():
                        bins.append(dict(family=family, predictor=name, evaluated_generator=generator,
                                         bin_low=index / 5, bin_high=(index + 1) / 5, candidates=int(mask.sum()),
                                         observed=float(truth[mask].mean()), predicted=float(risks[mask].mean())))
    selected = defaultdict(list)
    for row in primary(rows):
        selected[row["family"], row["method"], float(row["budget"])].append(row)
    errors = []
    for target in frontiers:
        family, method = target["family"], target["method"]
        if method in {"behavior_cloning", "error_budget_selector"}:
            continue
        for name in predictors:
            predicted = []
            has_forecast = False
            for budget in BUDGETS:
                group = selected[family, method, budget]
                active = [row for row in group if yes(row["deployed"])]
                has_forecast |= bool(group and all(row.get(f"{name}_risk", "") != "" for row in group))
                if not active or not all(row.get(f"{name}_risk", "") != "" for row in active):
                    continue
                risk = average(active, f"{name}_risk")
                mean_gain = average(active, f"{name}_gain") * len(active) / len(group)
                if qualify(risk, mean_gain):
                    predicted.append(average(active, f"{name}_mass") * len(active) / len(group))
            if has_forecast:
                estimate = max(predicted, default=0.0)
                actual = target["frontier_mass"]
                errors.append(dict(family=family, method=method, predictor=name, predicted_frontier=estimate,
                                   measured_frontier=actual, absolute_error=abs(estimate - actual)))
    return scores, bins, errors


def mechanisms(rows):
    groups = defaultdict(list)
    fixed_search = {row["case_id"]: float(row["optimism"]) for row in rows
                    if row["method"] == "search_control" and str(row["search_budget"]) == "1"}
    for row in rows:
        if row["method"] not in {"fixed_control", "search_control"}:
            continue
        key = tuple(row[name] for name in ("family", "condition", "horizon", "lookahead", "method",
                                          "search_budget", "prefix"))
        groups[key].append(row)
    summaries = []
    for key, group in sorted(groups.items()):
        values = {name: average(group, name) for name in (
            "raw_gain", "raw_mass", "optimism", "point_gain", "model_uncertainty", "policy_disagreement",
            "state_shift", "first_step_error", "coverage_score",
        )}
        if key[4] == "search_control":
            values["optimism_vs_fixed"] = float(np.mean([float(row["optimism"]) - fixed_search[row["case_id"]]
                                                          for row in group]))
        summaries.append(dict(zip(("family", "condition", "horizon", "lookahead", "method", "search_budget",
                                    "prefix"), key, strict=True), draws=len(group), **values))
    return summaries


def complete_full(rows):
    unique = defaultdict(set)
    controls = defaultdict(set)
    for row in rows:
        if row["condition"] == "primary":
            unique[row["family"]].add(row["dataset_id"])
        else:
            controls[row["family"]].add(row["case_id"])
    required = dict(branching=HELDOUT_DRAWS, continuous=HELDOUT_DRAWS,
                    pendulum=PUBLIC_COHORTS - PUBLIC_DEVELOPMENT)
    return all(len(unique[family]) == count for family, count in required.items()) and all(
        len(controls[family]) == DIAGNOSTIC_DRAWS * 14 for family in ("branching", "continuous")
    )


def aggregate_predictors(scores, errors, predictors=FEATURES):
    aggregate = []
    for name in predictors:
        brier, bias, absolute = [], [], []
        for family in FAMILIES:
            for row in scores:
                if row["family"] == family and row["predictor"] == name and row["evaluated_generator"] == "all":
                    brier.append(row["brier"])
                    bias.append(abs(row["predicted_harm"] - row["observed_harm"]))
            selected = [row["absolute_error"] for row in errors if row["family"] == family
                        and row["predictor"] == name]
            if selected:
                absolute.append(float(np.mean(selected)))
        if brier and absolute:
            aggregate.append(dict(predictor=name, brier=float(np.mean(brier)), calibration_bias=float(np.mean(bias)),
                                  frontier_mae=float(np.mean(absolute)), families=len(absolute)))
    return aggregate


def budget_checks(rows):
    groups = defaultdict(list)
    for row in rows:
        if row.get("error_budget", "") == "" or row["method"] not in {"audit", "search_control", "fixed_control"}:
            continue
        key = tuple(row[name] for name in ("family", "condition", "method", "generator", "horizon", "lookahead"))
        key += (row.get("search_budget", ""), row.get("prefix", ""))
        groups[key].append(row)
    columns = ("family", "condition", "method", "generator", "horizon", "lookahead", "search_budget", "prefix")
    output = []
    for key, group in sorted(groups.items()):
        point = np.array([float(row["point_gain"]) for row in group])
        truth = np.array([float(row["raw_gain"]) for row in group])
        absolute_error = np.abs(point - truth)
        for name in SCORES:
            budget = np.array([float(row[name]) for row in group])
            accepted = point - budget >= MIN_GAIN
            forecast = [row for row in group if row.get(f"{name}_risk", "") != ""]
            brier = None
            if forecast:
                brier = float(np.mean([(float(row[f"{name}_risk"]) - (float(row["raw_gain"]) < 0)) ** 2
                                       for row in forecast]))
            output.append(dict(zip(columns, key, strict=True), score=name, candidates=len(group),
                               absolute_coverage=float(np.mean(absolute_error <= budget + 1e-10)),
                               mean_absolute_error=float(absolute_error.mean()), mean_budget=float(budget.mean()),
                               mean_nonlinear_remainder=average(group, "remainder_max"),
                               accepted=int(accepted.sum()), harmful=int((accepted & (truth < 0)).sum()), brier=brier))
    return output


def results_markdown(profile, frontiers, aggregate, errors, scores):
    lines = ["# Offline RL confirmatory results", "", f"Run profile `{profile}`.", "",
             "## Reliable displacement", "",
             "| Family | Method | Mass | Budget | Gain | Deployments | Simultaneous mass interval |",
             "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for row in frontiers:
        interval = f"[{row['frontier_low']:.3f}, {row['frontier_high']:.3f}]" if "frontier_low" in row else "—"
        lines.append(f"| {row['family']} | {row['method']} | {row['frontier_mass']:.3f} | "
                     f"{row['frontier_budget']:.2f} | {row['frontier_gain']:+.3f} | "
                     f"{row['frontier_deployments']} | {interval} |")
    gates = {}
    selector = "error_budget_selector" if is_certificate(profile) else "joint_spaced"
    for family in ("branching", "continuous"):
        by_method = {row["method"]: row for row in frontiers if row["family"] == family}
        if selector in by_method:
            baseline = max(row["frontier_high"] for name, row in by_method.items() if name != selector)
            gates[family] = by_method[selector]["frontier_low"] - baseline
    algorithm_win = is_full(profile) and len(gates) == 2 and all(value >= MASS_WIN for value in gates.values())
    lines.extend(["", "The point frontier requires no more than 5% harm among deployments and at least +0.005 mean gain.",
                  "The public benchmark measures rare actions conditional on its fixed corpus and reset suite.",
                  "", "## Out-of-family prediction", "",
                  "| Predictor | Brier score | Calibration bias | Frontier absolute error | Families |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for row in aggregate:
        lines.append(f"| {row['predictor']} | {row['brier']:.4f} | {row['calibration_bias']:.4f} | "
                     f"{row['frontier_mae']:.4f} | {row['families']} |")
    by_name = {row["predictor"]: row for row in aggregate}
    predictor_win = False
    selected = (NATIVE if is_native(profile) else CENTERED if is_centered(profile)
                else "error_budget" if is_certificate(profile) else "joint_margin")
    controls = tuple(name for name in FEATURES if name != selected)
    nonzero_families = sorted({row["family"] for row in errors if row["predictor"] == selected
                               and row["predicted_frontier"] > 0.0 and row["measured_frontier"] > 0.0})
    if is_full(profile) and all(name in by_name and by_name[name]["families"] == 3 for name in (*controls, selected)):
        joint = by_name[selected]
        simpler = [by_name[name] for name in controls]
        best_error = min(row["frontier_mae"] for row in simpler)
        predictor_win = (best_error > 0.0 and joint["frontier_mae"] <= (1 - PREDICTOR_WIN) * best_error
                         and joint["brier"] <= min(row["brier"] for row in simpler))
        if is_certificate(profile):
            predictor_win = (predictor_win and bool(nonzero_families) and joint["calibration_bias"]
                             <= (1 - PREDICTOR_WIN) * min(row["calibration_bias"] for row in simpler))
    family_checks = {}
    if is_centered(profile):
        lookup = {(row["family"], row["predictor"]): row for row in scores if row["evaluated_generator"] == "all"}
        for family in FAMILIES:
            data = {method: lookup.get((family, method)) for method in (*FEATURES, "error_budget", selected)}
            passed = all(row is not None for row in data.values())
            if passed:
                candidate = data[selected]
                passed = candidate["brier"] <= min(data[name]["brier"] for name in FEATURES)
                if family != "branching":
                    old = data["error_budget"]
                    old_bias = abs(old["predicted_harm"] - old["observed_harm"])
                    new_bias = abs(candidate["predicted_harm"] - candidate["observed_harm"])
                    passed = passed and new_bias < old_bias and candidate["brier"] < old["brier"]
                if is_native(profile) and family == "pendulum":
                    centered = lookup.get((family, CENTERED))
                    passed = (passed and centered is not None and candidate["brier"] <= centered["brier"]
                              and centered["harm_auc"] is not None and candidate["harm_auc"] is not None
                              and candidate["harm_auc"] >= centered["harm_auc"])
            family_checks[family] = passed
        predictor_win = predictor_win and all(family_checks.values())
    gate_status = "met" if algorithm_win else "not established"
    predictor_status = "met" if predictor_win else "not established"
    lines.extend(["", "## Prespecified criteria", "", f"The frontier extension criterion was {gate_status}.",
                  f"The prediction criterion was {predictor_status}.", "",
                  "See the CSV tables for all budgets, the coverage and shift controls, and the breakdowns by generator."])
    return "\n".join(lines) + "\n", dict(algorithm_win=algorithm_win, predictor_win=predictor_win,
                                        simultaneous_extension_lower=gates, nonzero_forecast_families=nonzero_families,
                                        family_checks=family_checks)


def report(output, inputs, profile):
    rows = []
    commit = None
    manifests = []
    for path in sorted(inputs):
        manifest, records = checked_observations(path, "heldout")
        if manifest["profile"] != profile or (commit is not None and manifest["commit"] != commit):
            raise ValueError("Report shards must share a profile and commit")
        commit = manifest["commit"]
        manifests.append(file_hash(path / "manifest.json"))
        rows.extend(records)
    if not rows or len({row["candidate_id"] for row in rows}) != len(rows):
        raise ValueError("Report requires a nonempty collection of distinct held-out candidates")
    if is_full(profile) and not complete_full(rows):
        raise ValueError("Full report requires every registered dataset and mechanism case")
    curves = curve_table(rows)
    frontiers = frontier_table(curves)
    names = (*FEATURES, *SCORES) if is_certificate(profile) else tuple(FEATURES)
    if is_centered(profile):
        names = (*names, CENTERED)
    if is_native(profile):
        names = (*names, NATIVE)
    scores, bins, errors = predictor_tables(rows, frontiers, names)
    aggregate = aggregate_predictors(scores, errors, names)
    document, claims = results_markdown(profile, frontiers, aggregate, errors, scores)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("observations", rows), ("frontier_curves", curves), ("frontiers", frontiers),
                        ("predictor_scores", scores), ("calibration", bins), ("predictor_frontiers", errors),
                        ("mechanisms", mechanisms(rows))):
        write_csv(output / f"{name}.csv", table)
    (output / "report.md").write_text(document, encoding="utf-8")
    if is_certificate(profile):
        write_csv(output / "error_budget_checks.csv", budget_checks(rows))
    if is_native(profile):
        eligible = []
        for family in FAMILIES:
            cases = {row["case_id"]: yes(row["native_validated"]) for row in rows
                     if row["family"] == family and row["condition"] == "primary"}
            eligible.append(dict(family=family, cases=len(cases), validated=sum(cases.values())))
        write_csv(output / "native_validation.csv", eligible)
    outputs = {path.name: file_hash(path) for path in sorted(output.iterdir()) if path.is_file() and path.name != "manifest.json"}
    write_json(output / "manifest.json", dict(profile=profile, commit=commit, input_manifests=manifests,
                                              result=claims, outputs=outputs))
    print(f"Reported {len(rows)} held-out predictions and outcomes in {output}", flush=True)

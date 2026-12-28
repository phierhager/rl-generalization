"""Frozen controller evaluation and prespecified held-out comparisons."""

from collections import defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np

from confirmatory.report import mean_interval, risk_interval

from .experiment import identifier
from .learning import ALPHA, Controller, Representation
from .worlds import REFERENCE_RETURN, make_world, oracle, rollout


TARGET_GAIN = 0.90
TARGET_RECOVERY = 0.80
MAX_EFFECT_ERROR = 0.10
MAX_HARM = 0.05


@lru_cache(maxsize=32)
def known_value(world):
    return oracle(world)


def score(run):
    family, horizon, seed, scenario, method, shift = (
        run[field] for field in ("family", "horizon", "seed", "scenario", "method", "shift"))
    labels = dict(family=family, horizon=horizon, seed=seed, scenario=scenario, method=method)
    world = make_world(family, horizon, seed, scenario)
    target = world.target(scenario)
    reference = Controller(Representation(), world.interface.fallback)
    policies = {None: reference}
    for key, record in run["policies"].items():
        if identifier(record) != key:
            raise ValueError(f"frozen controller hash mismatch for {key}")
        policies[key] = Controller.restore(record, horizon)
    values = {}

    def evaluate(key, current):
        index = (key, current)
        if index not in values:
            trajectories = [rollout(current, policies[key], mode) for mode in (0, 1)]
            protected = set(current.interface.protected)
            values[index] = (mean(reward for reward, _, _ in trajectories),
                             any(set(actions) - protected for _, actions, _ in trajectories))
        return values[index]

    checkpoints, interventions, events = [], [], []
    for checkpoint in run["checkpoints"]:
        budget = checkpoint["budget"]
        current = world if budget <= shift else target
        key = checkpoint["policy"]
        actual_value, used_unprotected = evaluate(key, current)
        oracle_value = known_value(current)
        gain = actual_value - REFERENCE_RETURN
        oracle_gain = oracle_value - REFERENCE_RETURN
        checkpoints.append(dict(**labels, budget=budget, certified=key is not None, policy=key or "",
                                value=actual_value, gain=gain, oracle=oracle_value, oracle_gain=oracle_gain,
                                fraction=gain / oracle_gain if oracle_gain > 0 else None,
                                regret=oracle_value - actual_value,
                                violations=checkpoint["violations"], blocked=checkpoint["blocked"],
                                unresolved_actions=len(checkpoint["unresolved_deployment"]),
                                contested_deployment=used_unprotected))
        proposal = policies[checkpoint["proposal"]]
        estimate = checkpoint["forecast"]
        for token, prediction in estimate["effects"].items():
            action = int(token)
            observed = mean(rollout(current, proposal, mode, action)[0] for mode in (0, 1)) - REFERENCE_RETURN
            lower, upper = estimate["bounds"][token]
            interventions.append(dict(**labels, budget=budget, action=action, predicted=prediction,
                                      actual=observed, absolute_error=abs(prediction - observed),
                                      model_lower=lower, model_upper=upper,
                                      observed_root_transitions=estimate["root_visits"][token], protected=True))
        for token, (lower, upper) in checkpoint["unresolved_deployment"].items():
            action = int(token)
            actual = mean(rollout(current, reference, mode, action)[0] for mode in (0, 1)) - REFERENCE_RETURN
            interventions.append(dict(**labels, budget=budget, action=action, actual=actual, protected=False,
                                      return_lower=lower, return_upper=upper))
    for event in run["events"]:
        row = dict(**labels, **{key: value for key, value in event.items() if key != "row"})
        if event["kind"] == "certify":
            current = world if event["budget"] <= shift else target
            value, contested = evaluate(event["policy"], current)
            row.update(gain=value - REFERENCE_RETURN, harmful=value < REFERENCE_RETURN - 1e-12,
                       contested_deployment=contested)
        events.append(row)
    if world != target:
        key = next(checkpoint["policy"] for checkpoint in run["checkpoints"] if checkpoint["budget"] == shift)
        value, contested = evaluate(key, target)
        events.append(dict(**labels, kind="shift", budget=shift, policy=key, gain=value - REFERENCE_RETURN,
                           harmful=key is not None and value < REFERENCE_RETURN - 1e-12,
                           contested_deployment=contested))
    return checkpoints, interventions, events


def is_true(value):
    return value is True or value == "True"


def group_by(rows, fields):
    result = defaultdict(list)
    for row in rows:
        result[tuple(row[field] for field in fields)].append(row)
    return result


def summarize(checkpoints, interventions, events, smoke):
    grouping = ("family", "horizon", "scenario", "method", "budget")
    groups = group_by(checkpoints, grouping)
    stationary = [row for row in checkpoints if row["method"] == "directed" and row["scenario"] == "stationary"]
    cells = group_by(stationary, ("family", "horizon"))
    terminal_budget = max(int(row["budget"]) for row in stationary)
    final = [row for row in stationary if int(row["budget"]) == terminal_budget]
    gain_tail = ALPHA / len(cells)
    curves = []
    for key, rows in sorted(groups.items()):
        fractions = [float(row["fraction"]) for row in rows if row["fraction"] not in ("", None)]
        bounded = len(fractions) == len(rows) and all(-1 / 3 - 1e-10 <= value <= 1 + 1e-10 for value in fractions)
        lower = mean_interval(fractions, -1 / 3, 1.0, gain_tail)[0] if bounded else None
        curves.append(dict(zip(grouping, key, strict=True), draws=len(rows), fraction=mean(fractions) if fractions else None,
                           lower=lower, regret=mean(float(row["regret"]) for row in rows),
                           certified=sum(is_true(row["certified"]) for row in rows)))
    last_curves = [row for row in curves if row["scenario"] == "stationary" and row["method"] == "directed"
                   and int(row["budget"]) == terminal_budget]

    scored_scenarios = {"stationary", "new_reward", "drift"}
    risk_sources = [row for row in checkpoints if row["method"] == "directed" and row["scenario"] in scored_scenarios]
    risk_groups = group_by(risk_sources, ("family", "horizon", "scenario"))
    risk_events = group_by(events, ("family", "horizon", "scenario", "method"))
    run_events = group_by(events, ("family", "horizon", "seed", "scenario", "method"))
    risk_tail = ALPHA / (2 * len(risk_groups))
    risks = []
    for (family, horizon, scenario), rows in sorted(risk_groups.items()):
        related = risk_events[family, horizon, scenario, "directed"]
        certified = {row["seed"] for row in related if row["kind"] == "certify"}
        harmful = {row["seed"] for row in related if is_true(row.get("harmful"))}
        draws = len({row["seed"] for row in rows})
        risks.append(dict(family=family, horizon=horizon, scenario=scenario, draws=draws, certified=len(certified),
                          harmed=len(harmful), upper=risk_interval(len(harmful), draws, risk_tail)[1],
                          conditional_upper=risk_interval(len(harmful), len(certified), risk_tail)[1]))

    by_run = group_by(checkpoints, ("family", "horizon", "seed", "scenario", "method"))
    speed, transfer, fallback_lags, drift_recovery = [], [], [], []
    for row in final:
        group = (row["family"], row["horizon"], row["seed"])

        def time_to_target(method):
            rows = by_run[(*group, "stationary", method)]
            return min((int(item["budget"]) for item in rows if float(item["fraction"] or 0) >= TARGET_RECOVERY),
                       default=terminal_budget)

        def curve_area(method):
            ordered = sorted(by_run[(*group, "stationary", method)], key=lambda row: int(row["budget"]))
            budgets = [0, *(int(item["budget"]) for item in ordered)]
            fractions = [0.0, *(float(item["fraction"] or 0) for item in ordered)]
            return float(np.trapezoid(fractions, budgets) / terminal_budget)

        speed.append((time_to_target("directed"), time_to_target("uniform")))
        transfer.append(curve_area("directed") - curve_area("cold"))
        for scenario in ("drift", "new_reward"):
            scenario_run = (*group, scenario, "directed")
            timed_events = run_events[scenario_run]
            shift = next(event for event in timed_events if event["kind"] == "shift")
            shifted_at = int(shift["budget"])
            if shift["policy"]:
                lag = min((int(event["budget"]) - shifted_at for event in timed_events
                           if event["kind"] == "invalidate" and event["policy"] == shift["policy"]
                           and int(event["budget"]) > shifted_at), default=terminal_budget - shifted_at + 1)
                fallback_lags.append(lag)
            for checkpoint in by_run[scenario_run]:
                if int(checkpoint["budget"]) == shifted_at + 1024:
                    drift_recovery.append(dict(scenario=scenario, family=group[0], horizon=group[1],
                                               fraction=checkpoint["fraction"]))
    speedup = 1 - mean(pair[0] for pair in speed) / mean(pair[1] for pair in speed)
    transfer_lower = mean_interval(transfer, -4 / 3, 4 / 3, ALPHA)[0]
    errors = group_by([row for row in interventions if row["scenario"] == "stationary"
                       and row["method"] == "directed" and int(row["budget"]) == terminal_budget
                       and is_true(row["protected"])], ("family", "horizon"))
    effect_mae = max(mean(float(row["absolute_error"]) for row in rows) for rows in errors.values())
    recovery = group_by(drift_recovery, ("scenario", "family", "horizon"))
    min_recovery = min((mean(float(row["fraction"]) for row in rows) for rows in recovery.values()), default=None)
    assumptions = [int(row["violations"]) == 0 for row in checkpoints]
    contested = [row for row in (*checkpoints, *events) if row["scenario"] in ("twin_good", "twin_bad")]
    abstained = not any(is_true(row.get("contested_deployment")) for row in contested)
    gates = dict(near_oracle=all(row["lower"] is not None and row["lower"] >= TARGET_GAIN for row in last_curves),
                 sample_efficiency=speedup >= 0.25, transfer=transfer_lower > 0,
                 intervention_accuracy=effect_mae <= MAX_EFFECT_ERROR,
                 protected_exploration=all(assumptions), indistinguishable_worlds=abstained,
                 harm=all(max(row["upper"], row["conditional_upper"]) <= MAX_HARM for row in risks),
                 adaptation=max(fallback_lags, default=0) <= 256 and min_recovery is not None
                 and min_recovery >= TARGET_RECOVERY)
    summary = dict(profile="smoke" if smoke else "registered", terminal_budget=terminal_budget,
                   directed_terminal_fraction=mean(float(row["fraction"] or 0) for row in final),
                   speedup=speedup, prior_gain_auc=mean(transfer), prior_gain_lower=transfer_lower,
                   worst_group_effect_mae=effect_mae, worst_group_shift_recovery=min_recovery,
                   maximum_fallback_delay=max(fallback_lags, default=None), stale_certifications=len(fallback_lags),
                   gates=gates if not smoke else None, accepted=all(gates.values()) if not smoke else None)
    return curves, risks, summary


def markdown(curves, risks, summary):
    terminal = summary["terminal_budget"]
    lines = ["# Online generalization study", "", f"Profile **{summary['profile']}**. Terminal budget {terminal:,}.", "",
             "## Oracle gain over fallback", "",
             "| Family | Horizon | Method | Draws | Certified | Fraction of oracle gain | Lower bound |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for row in curves:
        if row["scenario"] == "stationary" and int(row["budget"]) == terminal:
            fraction = "n/a" if row["fraction"] is None else f"{row['fraction']:.3f}"
            lower = "n/a" if row["lower"] is None else f"{row['lower']:.3f}"
            lines.append(f"| {row['family']} | {row['horizon']} | {row['method']} | {row['draws']} | "
                         f"{row['certified']} | {fraction} | {lower} |")
    lines.extend(["", "## Expected-return harm", "",
                  "| Family | Horizon | Scenario | Draws | Certified | Harmed | Upper bound | Conditional upper |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"])
    for row in risks:
        lines.append(f"| {row['family']} | {row['horizon']} | {row['scenario']} | {row['draws']} | {row['certified']} | "
                     f"{row['harmed']} | {row['upper']:.1%} | {row['conditional_upper']:.1%} |")
    lines.extend(["", f"Directed probing saved {summary['speedup']:.1%} of the budget to reach 80% of oracle gain.",
                  f"The prior changed normalized learning-curve area by {summary['prior_gain_auc']:+.3f}.",
                  f"The worst group intervention error was {summary['worst_group_effect_mae']:.3f}."])
    if summary["worst_group_shift_recovery"] is not None:
        lines.append(f"The worst group recovered {summary['worst_group_shift_recovery']:.1%} of oracle gain "
                     "within 1,024 interactions after the shift.")
    if summary["gates"] is not None:
        lines.extend(["", "## Registered gates", ""])
        lines.extend(f"- {key.replace('_', ' ').capitalize()} {'passed' if result else 'failed'}"
                     for key, result in summary["gates"].items())
    return "\n".join(lines) + "\n"

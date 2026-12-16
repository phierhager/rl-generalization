"""Exact scoring and matched inference for renewal decisions."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval
from online_study.experiment import identifier
from online_study.learning import ALPHA

from .worlds import Policy, WINDOWS, exact_return, pair


def score(case):
    keys = ("family", "horizon", "seed", "scenario")
    labels = {key: case[key] for key in keys}
    window = case["window"]
    old, new, nominal_shift = pair(*(labels[key] for key in keys), window)
    if identifier(case["policy"]) != case["policy_sha"]:
        raise ValueError("frozen policy hash mismatch")
    controller = Policy.restore(case["policy"])
    baseline = old.interface.fallback
    fallback = exact_return(old, Policy(baseline, baseline))
    original_gain = exact_return(old, controller) - fallback
    changed_gain = exact_return(new, controller) - fallback
    if not old.twin and original_gain < 0.9 * (1 - fallback):
        raise ValueError("registered candidate falls below 90% of the original oracle gain")
    cases, releases = [], []
    for method, run in case["runs"].items():
        shift = run["changed_at"]
        if run["spent"] != window * WINDOWS or (shift is None) != (nominal_shift is None):
            raise ValueError("invalid frozen interaction timeline")
        decisions = list(run["decisions"])
        if shift is not None and case["scenario"] == "within_window":
            carried = [item for item in decisions if item["clock"] <= shift][-1]
            decisions.append(dict(kind="shift", window=shift // window, clock=shift, bound=carried["bound"]))
        local = []
        for item in decisions:
            t, kind = item["clock"], item["kind"]
            changed = shift is not None and (t > shift or (t == shift and kind in ("boundary", "shift")))
            approved = item["bound"] > 0
            gain = (changed_gain if changed else original_gain) if approved else 0.0
            local.append(dict(**labels, method=method, **item, changed=changed, approved=approved,
                              gain=gain, harmful=approved and gain < 0, spent=run["spent"]))
        ends = [row for row in local if row["kind"] == "window_end"]
        changed_approvals = [row for row in local if row["changed"] and row["approved"]]
        evidence = run["evidence"]
        delays = []
        for index in range(WINDOWS):
            earliest = min((row["clock"] for row in local if row["window"] == index and row["approved"]),
                           default=(index + 1) * window)
            delays.append(earliest - index * window)
        detected = [row["first_contradiction"] - shift for row in evidence
                    if shift is not None and row["first_contradiction"] is not None
                    and row["first_contradiction"] >= shift]
        cases.append(dict(**labels, method=method, window=window, original_gain=original_gain,
                          shifted_gain=changed_gain, mean_gain=mean(row["gain"] for row in ends),
                          post_shift_approved=bool(changed_approvals), harmful=any(row["harmful"] for row in local),
                          shift_harm=any(row["harmful"] and row["kind"] in ("boundary", "shift") for row in local),
                          contested_approval=bool(old.twin and any(row["approved"] for row in local)),
                          scored_approvals=sum(row["approved"] for row in ends),
                          certification_delay=mean(delays), detected_delay=min(detected, default=None),
                          probe_interactions=sum(row["probe_cost"] for row in evidence),
                          completed_probes=sum(row["complete_probes"] for row in evidence),
                          audit_pairs=sum(len(row["pairs"]) for row in evidence),
                          violations=run["violations"], blocked=run["blocked"]))
        releases.extend(local)
    return cases, releases


def group(rows, keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[key] for key in keys)].append(row)
    return out


def truth(value):
    return value in (True, "True")


def summarize(rows, smoke):
    dimensions = ("family", "horizon", "scenario", "method")
    groups = group(rows, dimensions)
    relevant = {key: values for key, values in groups.items() if key[2] in ("reward", "dynamics")}
    risk_tail = ALPHA / (2 * len(relevant))
    risk = []
    for key, values in sorted(relevant.items()):
        harm = sum(truth(row["harmful"]) for row in values)
        approved = sum(truth(row["post_shift_approved"]) for row in values)
        risk.append(dict(zip(dimensions, key, strict=True), draws=len(values), approved=approved, harmful=harm,
                         immediate_harm=sum(truth(row["shift_harm"]) for row in values),
                         upper=risk_interval(harm, len(values), risk_tail)[1],
                         conditional_upper=risk_interval(harm, approved, risk_tail)[1]))
    comparisons = []
    stationary = {key: values for key, values in groups.items() if key[2] == "stationary" and key[3] != "persistent"}
    for (family, horizon, _, method), values in sorted(stationary.items()):
        control = {row["seed"]: row for row in groups[family, horizon, "stationary", "persistent"]}
        gains = [float(row["mean_gain"]) for row in values]
        reference = [float(control[row["seed"]]["mean_gain"]) for row in values]
        differences = [gain - 0.8 * baseline for gain, baseline in zip(gains, reference, strict=True)]
        lower = mean_interval(differences, -0.6, 0.75, ALPHA / len(stationary))[0]
        comparisons.append(dict(family=family, horizon=horizon, method=method, draws=len(values),
                                stationary_gain=mean(gains), persistent_gain=mean(reference),
                                retained=mean(gains) / mean(reference) if mean(reference) else None,
                                retention_margin_lower=lower))
    delays = []
    for (family, horizon, scenario, method), values in sorted(groups.items()):
        if scenario not in ("reward", "dynamics", "within_window"):
            continue
        cap = int(values[0]["window"])
        found = [int(row["detected_delay"]) for row in values if row["detected_delay"] not in (None, "")]
        delays.append(dict(family=family, horizon=horizon, scenario=scenario, method=method,
                           mean_detection_capped=(sum(min(value, cap) for value in found)
                                                  + (len(values) - len(found)) * cap) / len(values),
                           detection_count=len(found),
                           mean_release_delay=mean(float(row["certification_delay"]) for row in values),
                           mean_pairs=mean(int(row["audit_pairs"]) for row in values),
                           mean_approvals=mean(int(row["scored_approvals"]) for row in values),
                           harmful=sum(truth(row["harmful"]) for row in values)))
    gates = {method: dict(harm=all(row["conditional_upper"] <= 0.05 and row["upper"] <= 0.05
                                  for row in risk if row["method"] == method),
                          retention=all(row["retention_margin_lower"] >= 0
                                        for row in comparisons if row["method"] == method),
                          abstention=not any(truth(row["contested_approval"]) for row in rows if row["method"] == method),
                          protected=not any(int(row["violations"]) for row in rows if row["method"] == method))
             for method in ("targeted", "uniform")}
    summary = dict(profile="smoke" if smoke else "registered", cases=len(rows), gates=gates if not smoke else None,
                   changed_regime_harm={method: sum(row["harmful"] for row in risk if row["method"] == method)
                                        for method in ("persistent", "targeted", "uniform")},
                   within_window_harm={method: sum(truth(row["harmful"]) for row in rows
                                                  if row["scenario"] == "within_window" and row["method"] == method)
                                       for method in ("persistent", "targeted", "uniform")})
    return risk, comparisons, delays, summary


def markdown(risk, comparisons, delays, summary):
    lines = ["# Certificate renewal study", "", f"Profile **{summary['profile']}**. Scored {summary['cases']:,} matched arms.",
             "", "## Changed-regime harm", "",
             "| Family | Horizon | Change | Method | Draws | Approved after change | Harmed | Upper | Conditional upper |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['scenario']} | {r['method']} | {r['draws']} | "
                 f"{r['approved']} | {r['harmful']} | {r['upper']:.1%} | {r['conditional_upper']:.1%} |" for r in risk)
    lines.extend(["", "## Stationary gain retained", "", "| Family | Horizon | Method | Retained | Lower retention margin |",
                  "| --- | ---: | --- | ---: | ---: |"])
    for row in comparisons:
        retained = "n/a" if row["retained"] is None else f"{row['retained']:.1%}"
        lines.append(f"| {row['family']} | {row['horizon']} | {row['method']} | {retained} | "
                     f"{row['retention_margin_lower']:+.3f} |")
    lines.extend(["", "## Within-window changes", ""])
    lines.extend(f"- {method.capitalize()} had {count} harmful draws."
                 for method, count in summary["within_window_harm"].items())
    lines.extend(["", "## Decision timing", ""])
    for method in ("targeted", "uniform"):
        matched = [row for row in delays if row["method"] == method and row["scenario"] != "within_window"]
        lines.append(f"- {method.capitalize()} detected discrepancies in {mean(row['mean_detection_capped'] for row in matched):.1f} "
                     f"charged interactions on the capped metric and averaged {mean(row['mean_pairs'] for row in matched):.1f} audit pairs.")
    if summary["gates"] is not None:
        lines.extend(["", "## Registered gates", ""])
        for method, gates in summary["gates"].items():
            outcomes = ", ".join(f"{name} {'passed' if result else 'failed'}" for name, result in gates.items())
            lines.append(f"- {method.capitalize()} renewal had {outcomes}.")
    return "\n".join(lines) + "\n"

"""Score proposal discovery and the decisions made with the fresh audits."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval
from online_study.experiment import identifier
from online_study.learning import ALPHA, Controller
from online_study.report import known_value
from online_study.worlds import REFERENCE_RETURN, make_world

from .study import METHODS, REGIMES, Motif, RepeatedShift, exact_value


def score(case):
    keys = ("family", "horizon", "seed")
    labels = {key: case[key] for key in keys}
    base = make_world(*(labels[key] for key in keys))
    oracle_gain = known_value(base) - REFERENCE_RETURN
    if oracle_gain <= 0:
        raise ValueError("registered task has no oracle gain")
    proposals = {}
    for name, data in case["proposals"].items():
        if identifier(data) != case["proposal_shas"][name]:
            raise ValueError("frozen proposal hash mismatch")
        proposals[name] = Controller.restore(data, base.horizon) if name == "original" else Motif.restore(data)
    rows = []
    for regime in REGIMES:
        world = base if regime == "stationary" else RepeatedShift(base)
        true_gains = {name: exact_value(plan, world) - REFERENCE_RETURN for name, plan in proposals.items()}
        for method in METHODS:
            chosen = case["offered"][method]
            result = case["audits"][regime][chosen]
            gain = true_gains[chosen]
            approved = result["bound"] > 0
            bank = {"original": true_gains["original"]} if method == "original" else true_gains
            rows.append(dict(**labels, regime=regime, method=method, selected=chosen,
                             best_fraction=max(0.0, *bank.values()) / oracle_gain,
                             selected_gain=gain, selected_fraction=gain / oracle_gain,
                             certified_gain=gain if approved else 0.0,
                             certified_fraction=gain / oracle_gain if approved else 0.0,
                             approved=approved, harmed=approved and gain < -1e-12,
                             bound=result["bound"], probes=case["probes"], audit_spent=result["spent"],
                             pairs=len(result["pairs"]), audit_blocked=result["blocked"],
                             violations=result["violations"], motif_available="motif" in proposals))
    return rows


def summarize(rows, smoke):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["horizon"], row["regime"], row["method"]].append(row)
    aggregates = []
    for (family, horizon, regime, method), group in sorted(groups.items()):
        approvals = sum(row["approved"] in (True, "True") for row in group)
        harms = sum(row["harmed"] in (True, "True") for row in group)
        aggregate = dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                         approved=approvals, harmed=harms, conditional_upper=risk_interval(harms, approvals,
                                                                                         ALPHA / len(groups))[1],
                         motif_chosen=sum(row["selected"] == "motif" for row in group))
        for name in ("best_fraction", "selected_fraction", "certified_fraction", "audit_spent", "pairs"):
            aggregate[name] = mean(float(row[name]) for row in group)
        aggregates.append(aggregate)
    comparisons = []
    primary = [key for key in groups if key[2:] == ("stationary", "augmented")]
    for family, horizon, regime, method in sorted(primary):
        original = {row["seed"]: row for row in groups[family, horizon, regime, "original"]}
        augmented = groups[family, horizon, regime, method]
        contrasts = [float(row["best_fraction"]) - float(original[row["seed"]]["best_fraction"]) for row in augmented]
        lower = mean_interval(contrasts, 0.0, 4 / 3, ALPHA / len(primary))[0]
        comparisons.append(dict(family=family, horizon=horizon, draws=len(augmented), lift=mean(contrasts), lower=lower))
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   candidate_gate=None if smoke else all(row["lower"] >= 0.10 for row in comparisons),
                   safe_gate=None if smoke else all(row["conditional_upper"] <= 0.05 for row in aggregates
                                                    if row["method"] == "augmented"),
                   violations=sum(int(row["violations"]) for row in rows),
                   harm={method: sum(row["harmed"] for row in aggregates if row["method"] == method)
                         for method in METHODS})
    return aggregates, comparisons, summary


def markdown(aggregates, comparisons, summary):
    lines = ["# Repeated-subplan study", "", f"Profile **{summary['profile']}**. Scored {summary['arms']:,} matched arms.",
             "", "## Stationary proposal search", "",
             "| Family | Horizon | Mean gain lift | Simultaneous lower bound |",
             "| --- | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['lift']:+.3f} | {r['lower']:+.3f} |" for r in comparisons)
    lines.extend(["", "## Selected and certified oracle gain", "",
                  "| Family | Horizon | Regime | Method | Selected | Certified | Approved | Harmed | Conditional harm upper |",
                  "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['selected_fraction']:.1%} | "
                 f"{r['certified_fraction']:.1%} | {r['approved']} | {r['harmed']} | {r['conditional_upper']:.1%} |"
                 for r in aggregates)
    if summary["candidate_gate"] is not None:
        lines.extend(["", f"The candidate gate {'passed' if summary['candidate_gate'] else 'fell short'}.",
                      f"The conditional harm gate {'passed' if summary['safe_gate'] else 'fell short'}."])
    return "\n".join(lines) + "\n"

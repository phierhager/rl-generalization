"""Evaluate frozen subplan edits and independent certification."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_repair import FAMILIES, HORIZONS, METHODS, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case, task
from online_replay import restore
from online_study.__main__ import ROOT
from online_study.experiment import identifier
from online_study.learning import ALPHA
from online_study.report import known_value
from online_study.worlds import REFERENCE_RETURN
from registered_online import Study


def score(case):
    keys = ("family", "horizon", "seed", "regime")
    labels = {key: case[key] for key in keys}
    world = task(*(labels[key] for key in keys))
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    bank = case["bank"]
    ordering, original = case["ordering"], case["original"]
    if identifier(dict(bank=bank, ordering=ordering, original=original)) != case["bank_sha"]:
        raise ValueError("frozen bank or ranking differs from its manifest")
    values = {}
    for name in ordering:
        candidate, actions = exact_evaluation(restore(name, bank[name], world.interface.horizon), world)
        if not actions.issubset(world.interface.protected):
            raise ValueError("repair candidate uses a deployment-only action")
        values[name] = (candidate - REFERENCE_RETURN) / oracle_gain
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        screen, audit = arm["screen"], arm["audit"]
        names = original if method == "original" else ordering
        if set(screen["pairs"]) != set(names) or screen["selected"] not in names:
            raise ValueError("screen did not use its assigned candidate bank")
        if arm["allowance"] != case["budget"] - screen["spent"] or audit["spent"] > arm["allowance"]:
            raise ValueError("confirmation exceeds the assigned interaction budget")
        best = max(0.0, *(values[name] for name in names))
        selected = values[screen["selected"]]
        approved = audit["bound"] > 0
        certified = selected if approved else 0.0
        pairs = [pair for samples in screen["pairs"].values() for pair in samples]
        boundary = getattr(world, "after", 0)
        reached = [pair for pair in pairs if boundary and len(pair["arrivals"]) >= boundary]
        reach_steps = sum(pair["arrivals"][boundary - 1] for pair in reached)
        test_steps = sum(pair["candidate_steps"] - pair["arrivals"][boundary - 1] for pair in reached)
        rows.append(dict(**labels, method=method, boundary=boundary, candidates=len(names),
                         selected=screen["selected"], selected_swap=screen["selected"].startswith("swap-"),
                         best=best, selected_gain=selected, selection_regret=best - selected, certified=certified,
                         near_oracle=certified >= 0.9 - 1e-12, approved=approved, harm=approved and selected < -1e-12,
                         screen_steps=screen["spent"], screen_pairs=len(pairs), reached_change=len(reached),
                         reach_steps=reach_steps, test_steps=test_steps, confirmation_steps=audit["spent"],
                         confirmation_pairs=len(audit["pairs"]),
                         violations=case["violations"] + screen["violations"] + audit["violations"]))
    return rows


def summarize(rows, smoke):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["horizon"], row["regime"], row["method"]].append(row)
    aggregates = []
    comparisons = []
    for (family, horizon, regime, method), group in sorted(groups.items()):
        approved = sum(yes(row["approved"]) for row in group)
        harmed = sum(yes(row["harm"]) for row in group)
        tail = ALPHA / (2 * len(groups))
        aggregates.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                               approved=approved, harmed=harmed,
                               near_oracle=sum(yes(row["near_oracle"]) for row in group),
                               selected_swap=sum(yes(row["selected_swap"]) for row in group),
                               unconditional_upper=risk_interval(harmed, len(group), tail)[1],
                               conditional_upper=risk_interval(harmed, approved, tail)[1],
                               **{field: mean(float(row[field]) for row in group) for field in (
                                   "candidates", "best", "selected_gain", "selection_regret", "certified",
                                   "screen_steps", "screen_pairs", "reached_change", "reach_steps", "test_steps",
                                   "confirmation_steps", "confirmation_pairs")}))
        if method == "original":
            continue
        control = {row["seed"]: row for row in groups[family, horizon, regime, "original"]}
        strata = defaultdict(list)
        for row in group:
            strata[row["boundary"]].append(float(row["certified"]) - float(control[row["seed"]]["certified"]))
        bounds = [mean_interval(values, -4 / 3, 4 / 3, ALPHA / (len(FAMILIES) * len(strata)))[0]
                  for values in strata.values()]
        comparisons.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                                certified_lift=mean(mean(values) for values in strata.values()), lower=mean(bounds)))
    primary = [row for row in comparisons if row["regime"] == "response_change" and str(row["horizon"]) == "128"
               and row["method"] == "expanded_progress"]
    gate = None if smoke else all(row["lower"] >= 0.10 for row in primary)
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows), repair_gate=gate,
                   violations=sum(int(row["violations"]) for row in rows))
    lines = ["# Repairing productive subplans", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.",
             "", "| Family | Horizon | Regime | Method | Certified lift | Lower bound |",
             "| --- | ---: | --- | --- | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['certified_lift']:+.3f} | "
                 f"{r['lower']:+.3f} |" for r in comparisons)
    if gate is not None:
        lines.extend(["", f"The horizon-128 response-repair gate {'passed' if gate else 'fell short'}."])
    lines.extend(["", "| Family | Horizon | Regime | Method | Proposal ceiling | Certified gain | Approved | Harmed | Conditional upper |",
                  "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['best']:.1%} | {r['certified']:.1%} | "
                 f"{r['approved']} | {r['harmed']} | {r['conditional_upper']:.1%} |" for r in aggregates)
    return {"curves.csv": aggregates, "comparisons.csv": comparisons}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_repair.py", "online_repair_study.py", "registered_online.py", "online_replay.py", "online_screening.py",
        "online_event.py", "online_interventions.py", "ONLINE_REPAIR_PROTOCOL.md", ".github/workflows/repair.yml",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Productive subplan repair", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

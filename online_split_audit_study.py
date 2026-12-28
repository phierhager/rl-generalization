"""Compare paired and separate return certificates on the same frozen policy."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_replay import restore
from online_split_audit import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case, task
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
    fit_budget, trial_budget, screen_budget, budget = PROFILES[case["smoke"]]
    bank, order = case["bank"], case["order"]
    if identifier(dict(bank=bank, order=order)) != case["bank_sha"] or set(bank) != set(order):
        raise ValueError("frozen bank or ranking differs from its manifest")
    selection, evidence = case["selection"], case["evidence"]
    name = selection["selected"]
    if name not in bank or set(selection["pairs"]) != set(bank):
        raise ValueError("selection differs from the frozen bank")
    if (case["probes"] != fit_budget or evidence["spent"] > trial_budget or selection["spent"] > screen_budget
            or case["allowance"] != budget - evidence["spent"] - selection["spent"]):
        raise ValueError("selection exceeds its assigned interaction budget")
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    controller = restore(name, bank[name], world.interface.horizon)
    value, actions = exact_evaluation(controller, world)
    if not actions.issubset(world.interface.protected):
        raise ValueError("frozen controller uses a deployment-only action")
    gain = (value - REFERENCE_RETURN) / oracle_gain
    rows = []
    for method in METHODS:
        run = case["arms"][method]
        spent = run["candidate_steps"] + run["reference_steps"]
        if spent > case["allowance"] or run["reference_steps"] != 2 * len(run["reference_returns"]):
            raise ValueError("confirmation exceeds its assigned interaction budget")
        approved = run["bound"] > 0
        certified = gain if approved else 0.0
        rows.append(dict(**labels, method=method, selected=name, policy_sha=bank[name]["sha"],
                         boundary=getattr(world, "after", 0), selected_gain=gain, certified=certified,
                         approved=approved, harm=approved and gain < -1e-12, near_oracle=certified >= 0.9 - 1e-12,
                         fit_steps=case["probes"], audition_steps=evidence["spent"], screen_steps=selection["spent"],
                         audit_steps=spent, candidate_steps=run["candidate_steps"], reference_steps=run["reference_steps"],
                         candidate_trials=len(run["candidate_returns"]), reference_trials=len(run["reference_returns"]),
                         reference_upper=run["upper"], bound=run["bound"],
                         violations=case["fit_violations"] + evidence["violations"] + selection["violations"] + run["violations"]))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    risks = defaultdict(list)
    for row in rows:
        cell = row["family"], int(row["horizon"]), row["regime"], row["method"]
        cells[cell].append(row)
        risks[*cell, int(row["boundary"])].append(row)
    expected_cells = len(FAMILIES) * len(HORIZONS) * len(REGIMES) * len(METHODS)
    if not smoke and (len(cells) != expected_cells or any(len(group) != len(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered draw")
    curves = []
    for (family, horizon, regime, method), group in sorted(cells.items()):
        curves.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                           approved=sum(yes(row["approved"]) for row in group), harmed=sum(yes(row["harm"]) for row in group),
                           near_oracle=sum(yes(row["near_oracle"]) for row in group),
                           **{name: mean(float(row[name]) for row in group) for name in (
                               "selected_gain", "certified", "audit_steps", "candidate_steps", "reference_steps",
                               "candidate_trials", "reference_trials")}))
    comparisons = []
    for family in FAMILIES:
        for horizon in HORIZONS:
            for regime in REGIMES:
                cell = family, horizon, regime
                control = {row["seed"]: row for row in cells[*cell, "paired"]}
                deltas = defaultdict(list)
                for row in cells[*cell, "split"]:
                    match = control[row["seed"]]
                    if row["policy_sha"] != match["policy_sha"]:
                        raise ValueError("conditions audited different controllers")
                    deltas[int(row["boundary"])].append(float(row["certified"]) - float(match["certified"]))
                primary = cell == ("gated", 128, "goal_change")
                if primary and not smoke and (set(deltas) != {1, 3} or {len(d) for d in deltas.values()} != {len(SEEDS) // 2}):
                    raise ValueError("goal changes differ from the preregistered timing strata")
                lower = mean(mean_interval(d, -1.0, 1.0, ALPHA / len(deltas))[0] for d in deltas.values()) if primary else None
                comparisons.append(dict(family=family, horizon=horizon, regime=regime, primary=primary,
                                        lift=mean(mean(d) for d in deltas.values()), lower=lower))
    bounds = []
    for (family, horizon, regime, method, boundary), group in sorted(risks.items()):
        approved = sum(yes(row["approved"]) for row in group)
        harmed = sum(yes(row["harm"]) for row in group)
        tail = ALPHA / (2 * len(risks))
        bounds.append(dict(family=family, horizon=horizon, regime=regime, method=method, boundary=boundary,
                           approved=approved, harmed=harmed, draws=len(group),
                           unconditional_upper=risk_interval(harmed, len(group), tail)[1],
                           conditional_upper=risk_interval(harmed, approved, tail)[1]))
    primary = next(row for row in comparisons if row["primary"])
    split = [row for row in bounds if row["method"] == "split"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   split_audit_gate=None if smoke else primary["lower"] >= 0.10,
                   harm_gate=None if smoke else all(max(row["conditional_upper"], row["unconditional_upper"]) <= 0.05
                                                    for row in split),
                   split_approvals=sum(row["approved"] for row in split), split_harms=sum(row["harmed"] for row in split),
                   max_harm_upper=max(row["conditional_upper"] for row in split),
                   violations=sum(int(row["violations"]) for row in rows))
    lines = ["# Certifying frozen controllers with separate return samples", "",
             f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Horizon | Regime | Method | Selected gain | Certified gain | Audit interactions | Approved | Harmed |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['selected_gain']:.1%} | "
                 f"{r['certified']:.1%} | {r['audit_steps']:.0f} | {r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        lines.extend(["", f"The primary lift was {primary['lift']:+.1%}, with a lower bound of {primary['lower']:+.1%}.",
                      f"The split-audit gate {'passed' if summary['split_audit_gate'] else 'fell short'}.",
                      f"The 5% harm gate {'passed' if summary['harm_gate'] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": comparisons, "risks.csv": bounds}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_split_audit.py", "online_split_audit_study.py", "online_goal_repair.py", "online_repair.py",
        "registered_online.py", "online_replay.py", "online_screening.py", "online_event.py", "online_interventions.py",
        "ONLINE_SPLIT_AUDIT_PROTOCOL.md", ".github/workflows/split-audit.yml", "online_repair_tests/test_repair.py",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif", "online_split_audit_tests"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Split return audit", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS, sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

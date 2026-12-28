"""Score protected goal repair on fresh draws and frozen controllers."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_goal_repair import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case, task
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
    fit_budget, trial_budget, screen_budget, budget = PROFILES[case["smoke"]]
    if case["probes"] != fit_budget:
        raise ValueError("fitting differs from the registered interaction budget")
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    original = case["arms"]["original"]["bank"]
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        bank, order = arm["bank"], arm["order"]
        if identifier(dict(bank=bank, order=order)) != arm["bank_sha"] or set(bank) != set(order):
            raise ValueError("frozen bank or ranking differs from its manifest")
        if {name: data for name, data in bank.items() if name != "repaired"} != original:
            raise ValueError("arms started from different candidate banks")
        evidence, screen, audit = arm["evidence"], arm["screen"], arm["audit"]
        trials = evidence["trials"]
        if evidence["spent"] != sum(trial["spent"] for trial in trials) or evidence["spent"] > trial_budget:
            raise ValueError("protected auditions exceed their assigned interaction budget")
        if any(trial["spent"] != 1 + trial["replay_steps"] + len(trial["tape"]) for trial in trials):
            raise ValueError("a protected trial has unaccounted interactions")
        if set(screen["pairs"]) != set(bank) or screen["selected"] not in bank:
            raise ValueError("screen did not use its frozen bank")
        used = evidence["spent"] + screen["spent"]
        if (screen["spent"] > (trial_budget if method == "original" else screen_budget)
                or arm["allowance"] != budget - used or audit["spent"] > arm["allowance"]):
            raise ValueError("selection or confirmation exceeds its assigned interaction budget")
        values = {}
        for name in order:
            controller = restore(name, bank[name], world.interface.horizon)
            if name == "repaired":
                (boundary, repaired), = controller.by_phase
                productive = {identifier(t["tape"]) for t in trials if t["productive"]}
                if boundary != evidence["boundary"] or any(identifier(path) not in productive for _, path in repaired.recipes):
                    raise ValueError("replacement uses a route outside the protected trial evidence")
            value, actions = exact_evaluation(controller, world)
            if not actions.issubset(world.interface.protected):
                raise ValueError("frozen controller uses a deployment-only action")
            values[name] = (value - REFERENCE_RETURN) / oracle_gain
        best = max(0.0, *values.values())
        selected = values[screen["selected"]]
        approved = audit["bound"] > 0
        certified = selected if approved else 0.0
        rows.append(dict(**labels, method=method, boundary=getattr(world, "after", 0), candidates=len(bank),
                         selected=screen["selected"], best=best, selected_gain=selected, certified=certified,
                         selection_regret=best - selected, near_oracle=certified >= 0.9 - 1e-12,
                         approved=approved, harm=approved and selected < -1e-12,
                         fit_steps=case["probes"], detected=evidence["boundary"] is not None,
                         detected_boundary=evidence["boundary"], detection_steps=evidence["detection_steps"],
                         audition_steps=evidence["spent"], audition_resets=len(trials),
                         replay_steps=sum(trial["replay_steps"] for trial in trials),
                         edit_steps=sum(len(trial["tape"]) for trial in trials),
                         productive_trials=sum(trial["productive"] for trial in trials),
                         screen_steps=screen["spent"], screen_pairs=sum(map(len, screen["pairs"].values())),
                         confirmation_steps=audit["spent"], confirmation_pairs=len(audit["pairs"]),
                         violations=case["violations"] + evidence["violations"] + screen["violations"] + audit["violations"]))
    return rows


def summarize(rows, smoke):
    groups = defaultdict(list)
    strata = defaultdict(list)
    for row in rows:
        cell = row["family"], int(row["horizon"]), row["regime"], row["method"]
        groups[cell].append(row)
        strata[*cell, int(row["boundary"])].append(row)
    if not smoke:
        expected = len(FAMILIES) * len(HORIZONS) * len(REGIMES) * len(METHODS)
        if len(groups) != expected or any(len(group) != len(SEEDS) for group in groups.values()):
            raise ValueError("the report does not include every registered draw")
    aggregates = []
    for (family, horizon, regime, method), group in sorted(groups.items()):
        aggregates.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                               approved=sum(yes(row["approved"]) for row in group),
                               harmed=sum(yes(row["harm"]) for row in group),
                               detected=sum(yes(row["detected"]) for row in group),
                               near_oracle=sum(yes(row["near_oracle"]) for row in group),
                               **{field: mean(float(row[field]) for row in group) for field in (
                                   "candidates", "best", "selected_gain", "selection_regret", "certified",
                                   "audition_steps", "replay_steps", "edit_steps", "productive_trials",
                                   "screen_steps", "confirmation_steps", "confirmation_pairs")}))
    comparisons = []
    for family in FAMILIES:
        for horizon in HORIZONS:
            for other in ("original", "random_suffix"):
                cell = family, horizon, "goal_change"
                control = {row["seed"]: row for row in groups[*cell, other]}
                contrasts = defaultdict(list)
                for row in groups[*cell, "edited_suffix"]:
                    contrasts[int(row["boundary"])].append(float(row["certified"]) - float(control[row["seed"]]["certified"]))
                tail = ALPHA / (len(FAMILIES) * len(HORIZONS) * 2 * 2)
                bounds = [mean_interval(values, -4 / 3, 4 / 3, tail)[0] for values in contrasts.values()]
                if not smoke and (set(contrasts) != {1, 3} or {len(d) for d in contrasts.values()} != {len(SEEDS) // 2}):
                    raise ValueError("goal changes differ from the preregistered timing strata")
                comparisons.append(dict(family=family, horizon=horizon, control=other,
                                        certified_lift=mean(mean(d) for d in contrasts.values()), lower=mean(bounds)))
    risks = []
    for (family, horizon, regime, method, boundary), group in sorted(strata.items()):
        n = len(group)
        approvals = sum(yes(row["approved"]) for row in group)
        harms = sum(yes(row["harm"]) for row in group)
        tail = ALPHA / (2 * len(strata))
        risks.append(dict(family=family, horizon=horizon, regime=regime, method=method, boundary=boundary,
                          draws=n, approved=approvals, harmed=harms,
                          unconditional_upper=risk_interval(harms, n, tail)[1],
                          conditional_upper=risk_interval(harms, approvals, tail)[1]))
    primary = [row for row in comparisons if row["horizon"] == 128]
    safe = [row for row in risks if row["method"] == "edited_suffix"]
    changes = [row for row in aggregates if row["method"] == "edited_suffix" and row["regime"] == "goal_change"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   goal_repair_gate=None if smoke else all(row["lower"] >= (0.10 if row["control"] == "original" else 0.0)
                                                           for row in primary),
                   harm_gate=None if smoke else all(max(row["conditional_upper"], row["unconditional_upper"]) <= 0.05
                                                    for row in safe),
                   max_goal_harm_upper=max(row["conditional_upper"] for row in safe if row["regime"] == "goal_change"),
                   goal_approvals=sum(row["approved"] for row in changes),
                   goal_harms=sum(row["harmed"] for row in changes),
                   violations=sum(int(row["violations"]) for row in rows))
    lines = ["# Learning replacement segments after a goal change", "",
             f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Horizon | Regime | Method | Proposal ceiling | Certified gain | Detected | Approved | Harmed |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['best']:.1%} | {r['certified']:.1%} | "
                 f"{r['detected']} | {r['approved']} | {r['harmed']} |" for r in aggregates)
    lines.extend(["", "| Family | Horizon | Control | Certified lift | Lower bound |", "| --- | ---: | --- | ---: | ---: |"])
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['control']} | {r['certified_lift']:+.1%} | {r['lower']:+.1%} |"
                 for r in comparisons)
    if not smoke:
        lines.extend(["", f"The goal-repair gate {'passed' if summary['goal_repair_gate'] else 'fell short'}.",
                      f"The 5% harm gate {'passed' if summary['harm_gate'] else 'fell short'}."])
    return {"curves.csv": aggregates, "comparisons.csv": comparisons, "risks.csv": risks}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_goal_repair.py", "online_goal_repair_study.py", "online_repair.py", "registered_online.py",
        "online_replay.py", "online_screening.py", "online_event.py", "online_interventions.py",
        "ONLINE_GOAL_REPAIR_PROTOCOL.md", ".github/workflows/goal-repair.yml", "online_repair_tests/test_repair.py",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif", "online_goal_repair_tests"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Protected goal repair", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

"""Score location-aware repair trials against a frozen source and matched controls."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_replay import restore
from online_study.__main__ import ROOT
from online_study.experiment import identifier
from online_study.learning import ALPHA
from online_study.report import known_value
from online_study.worlds import REFERENCE_RETURN
from online_timed_edits import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case, task
from registered_online import Study


def score(case):
    keys = ("family", "horizon", "seed", "regime")
    labels = {key: case[key] for key in keys}
    world = task(*(labels[key] for key in keys))
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    fitting, audition_budget, screening_budget, budget = PROFILES[case["smoke"]]
    source_cost = case["source_trials"]["spent"]
    if case["fitted"] != fitting or source_cost > audition_budget // 4:
        raise ValueError("source selection exceeds its assigned interaction budget")
    original = {name: data for name, data in case["arms"]["original"]["bank"].items() if name != "repaired"}
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        bank, order = arm["bank"], arm["order"]
        if identifier(dict(bank=bank, order=order)) != arm["bank_sha"] or set(bank) != set(order):
            raise ValueError("frozen bank or ranking differs from its manifest")
        if {name: data for name, data in bank.items() if name != "repaired"} != original:
            raise ValueError("repair arms used different frozen sources or banks")
        evidence, screen, audit = (arm[key] for key in ("evidence", "selected", "audit"))
        trials = evidence["trials"]
        if sum(1 + t["replay_steps"] + len(t["tape"]) for t in trials) != evidence["spent"]:
            raise ValueError("auditions contain unaccounted interactions")
        cost = audit["candidate_steps"] + audit["reference_steps"]
        spent = source_cost + evidence["spent"] + screen["spent"]
        if (source_cost + evidence["spent"] > audition_budget or screen["spent"] > screening_budget
                or arm["allowance"] != budget - spent or cost > arm["allowance"]):
            raise ValueError("trial or confirmation exceeds its assigned interaction budget")
        values = {}
        for name in order:
            plan = restore(name, bank[name], world.interface.horizon)
            if name == "repaired":
                (boundary, repaired), = plan.by_phase
                productive = {identifier(t["tape"]) for t in trials if t["productive"]}
                if (identifier(plan.pooled.record()) != identifier(case["source"]["pooled"])
                        or boundary != evidence["boundary"] or any(identifier(path) not in productive for _, path in repaired.recipes)):
                    raise ValueError("repair does not match the protected evidence")
            value, actions = exact_evaluation(plan, world)
            if not actions.issubset(world.interface.protected):
                raise ValueError("frozen controller uses a deployment-only action")
            values[name] = (value - REFERENCE_RETURN) / oracle_gain
        name = screen["selected"]
        if name not in bank or set(screen["pairs"]) != set(bank):
            raise ValueError("screen did not use the frozen bank")
        gain = values[name]
        approved = audit["bound"] > 0
        rows.append(dict(**labels, method=method, boundary=world.after, selected=name, selected_gain=gain,
                         best=max(0.0, *values.values()), certified=gain if approved else 0.0, approved=approved,
                         harm=approved and gain < -1e-12, detects=evidence["boundary"] is not None,
                         timing_first=evidence.get("timing_first", False),
                         repaired_cues=len(bank["repaired"]["data"]["by_phase"][0][1]["recipes"]) if "repaired" in bank else 0,
                         fit_steps=case["fitted"], source_steps=source_cost, audition_steps=evidence["spent"],
                         replay_steps=sum(t["replay_steps"] for t in trials), screen_steps=screen["spent"], audit_steps=cost,
                         violations=sum(block["violations"] for block in (case["source_trials"], evidence, screen, audit))
                         + case["fit_violations"]))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    strata = defaultdict(list)
    for row in rows:
        key = row["family"], row["regime"], row["method"]
        cells[key].append(row)
        strata[*key, int(row["boundary"])].append(row)
    if not smoke and (len(cells) != len(FAMILIES) * len(REGIMES) * len(METHODS)
                      or any(len(group) != len(SEEDS) for group in cells.values())
                      or any(len(group) != len(SEEDS) // 2 for group in strata.values())):
        raise ValueError("the report does not include every registered draw and timing")
    curves = []
    comparisons = []
    for (family, regime, method), group in sorted(cells.items()):
        timing = {b: values for (f, r, m, b), values in strata.items() if (f, r, m) == (family, regime, method)}
        tail = ALPHA / (len(FAMILIES) * len(REGIMES) * 2)
        low = mean(mean_interval([float(r["certified"]) for r in values], -1 / 3, 1, tail)[0] for values in timing.values())
        curves.append(dict(family=family, regime=regime, method=method, draws=len(group), recovery_lower=low,
                           approved=sum(yes(r["approved"]) for r in group), harmed=sum(yes(r["harm"]) for r in group),
                           detected=sum(yes(r["detects"]) for r in group), timing_first=sum(yes(r["timing_first"]) for r in group),
                           **{name: mean(float(r[name]) for r in group) for name in (
                               "best", "selected_gain", "certified", "repaired_cues", "audition_steps", "replay_steps", "audit_steps")}))
        if method == "original":
            continue
        for control in ("original", "local_first") if method == "timed" else ("original",):
            reference = {row["seed"]: float(row["certified"]) for row in cells[family, regime, control]}
            differences = [[float(r["certified"]) - reference[r["seed"]] for r in values] for values in timing.values()]
            primary = (family, regime, method, control) == ("gated", "goal_change", "timed", "original")
            tail = ALPHA / 2 if primary else ALPHA / (len(FAMILIES) * len(REGIMES) * 3 * 2)
            comparisons.append(dict(family=family, regime=regime, method=method, control=control, primary=primary,
                                    lift=mean(mean(d) for d in differences),
                                    lower=mean(mean_interval(d, -4 / 3, 4 / 3, tail)[0] for d in differences)))
    harms = []
    for (family, regime, method, boundary), group in sorted(strata.items()):
        approved = sum(yes(r["approved"]) for r in group)
        harm = sum(yes(r["harm"]) for r in group)
        tail = ALPHA / (2 * len(strata))
        harms.append(dict(family=family, regime=regime, method=method, boundary=boundary, draws=len(group),
                          approved=approved, harmed=harm, harm_upper=risk_interval(harm, len(group), tail)[1],
                          conditional_harm_upper=risk_interval(harm, approved, tail)[1]))
    primary = next(row for row in comparisons if row["primary"])
    approach = [r for r in curves if r["method"] == "timed"]
    risk = [r for r in harms if r["method"] == "timed"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   edit_gate=None if smoke else primary["lower"] >= 0.10,
                   recovery_gate=None if smoke else all(r["recovery_lower"] >= 0.80 for r in approach),
                   harm_gate=None if smoke else all(max(r["harm_upper"], r["conditional_harm_upper"]) <= 0.05 for r in risk),
                   violations=sum(int(r["violations"]) for r in rows))
    lines = ["# Prioritizing edits by guard failure", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Regime | Method | Proposal ceiling | Certified gain | Lower bound | Approved | Harmed |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['regime']} | {r['method']} | {r['best']:.1%} | {r['certified']:.1%} | "
                 f"{r['recovery_lower']:.1%} | {r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        lines.extend(["", f"The primary lift was {primary['lift']:+.1%}, with a lower bound of {primary['lower']:+.1%}."])
        for gate, label in (("edit_gate", "The edit gate"), ("recovery_gate", "The within-episode recovery gate"),
                            ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": comparisons, "risks.csv": harms}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_timed_edits.py", "online_timed_edits_study.py", "online_warm_repair.py", "online_source_screen.py",
        "online_composition.py", "online_split_audit.py", "online_goal_repair.py", "online_repair.py", "registered_online.py",
        "online_replay.py", "online_screening.py", "online_event.py", "online_interventions.py", "ONLINE_TIMED_EDITS_PROTOCOL.md",
        ".github/workflows/timed-edits.yml", "online_repair_tests/test_repair.py", "confirmatory/report.py",
        "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif", "online_timed_edits_tests"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Timed protected edits", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

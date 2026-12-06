"""Score paired controlled comparisons of prefixes used to learn a repair."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_replay import restore
from online_source_screen import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, SEEDS, SMOKE_SEEDS
from online_source_screen import freeze_case, rank_sources, task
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
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    original = case["arms"]["observed"]["fit_sha"]
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        if method != "refined" and arm["fit_sha"] != original:
            raise ValueError("source rules received different fitting evidence")
        bank, ordering = arm["bank"], arm["ordering"]
        if identifier(dict(bank=bank, ordering=ordering)) != arm["bank_sha"] or set(bank) != set(ordering):
            raise ValueError("frozen bank or ranking differs from its manifest")
        source, evidence, selection, audit = (arm[key] for key in ("source_trials", "evidence", "selection", "audit"))
        records = source["trials"]
        source_index = arm["selected_source"]
        if len(records) != len(arm["sources"]) or len(set(map(len, records))) > 1:
            raise ValueError("source comparisons did not use matched reset rounds")
        if method in {"tested", "refined"} and records and source_index != rank_sources(records):
            raise ValueError("chosen source differs from the frozen screen evidence")
        if source["spent"] != sum(1 + len(t["tape"]) for group in records for t in group):
            raise ValueError("source test has unaccounted interactions")
        spent = source["spent"] + evidence["spent"] + selection["spent"]
        audit_steps = audit["candidate_steps"] + audit["reference_steps"]
        if (arm["fit_steps"] != fit_budget or source["spent"] > trial_budget // 4
                or source["spent"] + evidence["spent"] > trial_budget or selection["spent"] > screen_budget
                or arm["allowance"] != budget - spent or audit_steps > arm["allowance"]):
            raise ValueError("selection or confirmation exceeds its assigned interaction budget")
        name = selection["selected"]
        if name not in bank or set(selection["pairs"]) != set(bank):
            raise ValueError("selection differs from the frozen bank")
        values = {}
        for candidate in ordering:
            policy = restore(candidate, bank[candidate], world.interface.horizon)
            if candidate in {"source", "repaired"}:
                if identifier(policy.pooled.record()) != identifier(arm["sources"][source_index]):
                    raise ValueError("candidate differs from its chosen prefix")
            value, actions = exact_evaluation(policy, world)
            if not actions.issubset(world.interface.protected):
                raise ValueError("frozen controller uses a deployment-only action")
            values[candidate] = (value - REFERENCE_RETURN) / oracle_gain
        gain = values[name]
        approved = audit["bound"] > 0
        certified = gain if approved else 0.0
        rows.append(dict(**labels, method=method, boundary=world.after, detected_boundary=evidence["boundary"],
                         source_index=source_index, selected=name, best=max(0.0, *values.values()),
                         selected_gain=gain, certified=certified, approved=approved, harm=approved and gain < -1e-12,
                         fit_steps=arm["fit_steps"], source_steps=source["spent"], audition_steps=evidence["spent"],
                         screen_steps=selection["spent"], audit_steps=audit_steps,
                         violations=sum(block["violations"] for block in (source, evidence, selection, audit)) + arm["fit_violations"]))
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
    contrasts = []
    for (family, regime, method), group in sorted(cells.items()):
        by_boundary = {boundary: scored for (f, r, m, boundary), scored in strata.items() if (f, r, m) == (family, regime, method)}
        tail = ALPHA / (len(FAMILIES) * len(REGIMES) * 2)
        gain_lower = mean(mean_interval([float(r["certified"]) for r in timing], -1 / 3, 1, tail)[0]
                          for timing in by_boundary.values())
        curves.append(dict(family=family, regime=regime, method=method, draws=len(group), gain_lower=gain_lower,
                           approved=sum(yes(r["approved"]) for r in group), harmed=sum(yes(r["harm"]) for r in group),
                           chosen_source=sum(r["selected"] == "source" for r in group),
                           chosen_repair=sum(r["selected"] == "repaired" for r in group),
                           **{name: mean(float(r[name]) for r in group) for name in (
                               "best", "selected_gain", "certified", "source_steps", "audition_steps", "screen_steps", "audit_steps")}))
        if method == "observed":
            continue
        for control in ("observed", "forecast") if method in {"tested", "refined"} else ("observed",):
            pairs = {r["seed"]: float(r["certified"]) for r in cells[family, regime, control]}
            deltas = [[float(r["certified"]) - pairs[r["seed"]] for r in timing] for timing in by_boundary.values()]
            lower = mean(mean_interval(d, -4 / 3, 4 / 3, tail / 5)[0] for d in deltas)
            contrasts.append(dict(family=family, regime=regime, method=method, control=control,
                                  lift=mean(mean(d) for d in deltas), lower=lower))
    harms = []
    for (family, regime, method, boundary), group in sorted(strata.items()):
        approvals = sum(yes(r["approved"]) for r in group)
        harmful = sum(yes(r["harm"]) for r in group)
        tail = ALPHA / (2 * len(strata))
        harms.append(dict(family=family, regime=regime, method=method, boundary=boundary, draws=len(group),
                          approved=approvals, harmed=harmful, harm_upper=risk_interval(harmful, len(group), tail)[1],
                          conditional_harm_upper=risk_interval(harmful, approvals, tail)[1]))
    primary = [r for r in contrasts if r["family"] == "delayed" and r["method"] == "tested" and r["control"] == "observed"]
    final = [r for r in curves if r["method"] == "refined"]
    final_harms = [r for r in harms if r["method"] == "refined"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   source_gate=None if smoke else all(r["lower"] >= 0.10 for r in primary),
                   recovery_gate=None if smoke else all(r["gain_lower"] >= 0.80 for r in final),
                   harm_gate=None if smoke else all(max(r["harm_upper"], r["conditional_harm_upper"]) <= 0.05 for r in final_harms),
                   violations=sum(int(r["violations"]) for r in rows))
    lines = ["# Screening prefixes for repair", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Regime | Method | Selected gain | Certified gain | Lower bound | Approved | Harmed |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['regime']} | {r['method']} | {r['selected_gain']:.1%} | {r['certified']:.1%} | "
                 f"{r['gain_lower']:.1%} | {r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        for gate, label in (("source_gate", "The source screening gate"), ("recovery_gate", "The within-episode recovery gate"),
                            ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": contrasts, "risks.csv": harms}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_source_screen.py", "online_source_screen_study.py", "online_composition.py", "online_split_audit.py",
        "online_goal_repair.py", "online_repair.py", "registered_online.py", "online_replay.py", "online_screening.py",
        "online_event.py", "online_interventions.py", "ONLINE_SOURCE_SCREEN_PROTOCOL.md", ".github/workflows/source-screen.yml",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif", "online_source_screen_tests"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Protected repair source screening", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

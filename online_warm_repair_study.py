"""Evaluate renewed certificates by an interaction-time recovery deadline."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import PhasePlan, exact_evaluation
from online_motif.study import Motif
from online_study.__main__ import ROOT
from online_study.experiment import identifier
from online_study.learning import ALPHA
from online_study.report import known_value
from online_study.worlds import REFERENCE_RETURN, make_world
from online_warm_repair import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case
from registered_online import Study


def score(case):
    labels = {key: case[key] for key in ("family", "horizon", "seed", "regime")}
    world = make_world(labels["family"], labels["horizon"], labels["seed"])
    target = world.target(labels["regime"])
    fit_budget, source_budget, shift, recovery, repair_budget = PROFILES[case["smoke"]]
    initial = case["initial"]
    initial_steps = initial["candidate_steps"] + initial["reference_steps"] if initial else 0
    spent = case["fitted"] + case["source_screen"]["spent"] + initial_steps + case["padding"]
    if (spent != shift or case["switch_clock"] != shift or case["shift"] != shift or case["fallback_clock"] != shift
            or case["fitted"] != fit_budget or case["source_screen"]["spent"] > source_budget):
        raise ValueError("clock differs from the registered change point")
    before_oracle = known_value(world) - REFERENCE_RETURN
    after_oracle = known_value(target) - REFERENCE_RETURN
    if min(before_oracle, after_oracle) < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    pre_approval = initial is not None and initial["bound"] > 0
    old_gain, stale_gain = 0.0, 0.0
    if case["source"] is not None:
        motif = Motif.restore(case["source"])
        policy = PhasePlan(motif.fallback, motif, ())
        value, actions = exact_evaluation(policy, world)
        stale, stale_actions = exact_evaluation(policy, target)
        if not (actions | stale_actions).issubset(world.interface.protected):
            raise ValueError("original controller uses a deployment-only action")
        old_gain = (value - REFERENCE_RETURN) / before_oracle
        stale_gain = (stale - REFERENCE_RETURN) / after_oracle
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        run, audit = arm["renewal"], arm["audit"]
        audit_steps = audit["candidate_steps"] + audit["reference_steps"] if audit else 0
        if run["spent"] > repair_budget or run["spent"] + audit_steps > recovery:
            raise ValueError("renewal exceeds the registered recovery budget")
        ledger = sum(1 + len(check["trace"]) for check in run["checks"]) + sum(trial["spent"] for trial in run["trials"])
        if ledger != run["spent"] or any(trial["spent"] != 1 + len(trial["trace"]) for trial in run["trials"]):
            raise ValueError("renewal contains unaccounted interactions")
        if identifier(arm["data"]) != arm["policy_sha"]:
            raise ValueError("recovery policy hash differs from its manifest")
        gain = 0.0
        if arm["data"] is not None:
            policy = PhasePlan.restore(arm["data"])
            value, actions = exact_evaluation(policy, target)
            if not actions.issubset(target.interface.protected):
                raise ValueError("recovered controller uses a deployment-only action")
            gain = (value - REFERENCE_RETURN) / after_oracle
        approved = audit is not None and audit["bound"] > 0
        elapsed = run["spent"] + audit_steps
        rows.append(dict(**labels, method=method, shift=shift, pre_approval=pre_approval, old_gain=old_gain,
                         pre_harm=pre_approval and old_gain < -1e-12, stale_gain=stale_gain,
                         stale_harm=pre_approval and stale_gain < -1e-12,
                         fallback_delay=case["fallback_clock"] - shift, alarm=run["alarm"],
                         selected_gain=gain, certified=gain if approved else 0.0, approved=approved,
                         harm=approved and gain < -1e-12, calibration_steps=audit_steps, repair_steps=run["spent"],
                         confirmation_delay=elapsed if approved else None, first_active=shift + elapsed if approved else None,
                         violations=case["pre_violations"] + run["violations"] + (audit["violations"] if audit else 0)))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[row["family"], int(row["horizon"]), row["regime"], row["method"]].append(row)
    if not smoke and (len(cells) != len(FAMILIES) * len(HORIZONS) * len(REGIMES) * len(METHODS)
                      or any(len(group) != len(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered draw")
    curves = []
    comparisons = []
    for (family, horizon, regime, method), group in sorted(cells.items()):
        approved = sum(yes(row["approved"]) for row in group)
        harm = sum(yes(row["harm"]) for row in group)
        pre_approvals = sum(yes(row["pre_approval"]) for row in group)
        pre_harm = sum(yes(row["pre_harm"]) for row in group)
        scores = [float(row["certified"]) for row in group]
        tail = ALPHA / (4 * len(cells))
        lower = mean_interval(scores, -1 / 3, 1, ALPHA / (len(FAMILIES) * len(HORIZONS) * len(REGIMES)))[0]
        curves.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                           pre_approvals=pre_approvals, pre_harm=pre_harm,
                           stale_harm=sum(yes(r["stale_harm"]) for r in group), approved=approved, harmed=harm,
                           certified=mean(scores), lower=lower,
                           pre_harm_upper=risk_interval(pre_harm, len(group), tail)[1],
                           pre_conditional_upper=risk_interval(pre_harm, pre_approvals, tail)[1],
                           harm_upper=risk_interval(harm, len(group), tail)[1],
                           conditional_upper=risk_interval(harm, approved, tail)[1],
                           maximum_fallback_delay=max(int(r["fallback_delay"]) for r in group),
                           alarms=sum(r["alarm"] not in (None, "") for r in group),
                           **{name: mean(float(r[name]) for r in group) for name in (
                               "old_gain", "selected_gain", "repair_steps", "calibration_steps")}))
        if method != "renew":
            baseline = {r["seed"]: float(r["certified"]) for r in cells[family, horizon, regime, "renew"]}
            lifts = [float(r["certified"]) - baseline[r["seed"]] for r in group]
            tail = ALPHA / (2 * len(FAMILIES) * len(HORIZONS) * len(REGIMES))
            comparisons.append(dict(family=family, horizon=horizon, regime=regime, method=method,
                                    lift=mean(lifts), lower=mean_interval(lifts, -4 / 3, 4 / 3, tail)[0]))
    repair = [r for r in curves if r["method"] == "repair"]
    changed = [r for r in repair if r["regime"] != "stationary"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   recovery_gate=None if smoke else all(row["lower"] >= 0.80 for row in changed),
                   fallback_gate=None if smoke else all(0 <= row["maximum_fallback_delay"] <= 256 for row in changed),
                   harm_gate=None if smoke else all(max(row[k] for k in ("pre_harm_upper", "pre_conditional_upper",
                                                                        "harm_upper", "conditional_upper")) <= 0.05 for row in repair),
                   violations=sum(int(r["violations"]) for r in rows))
    lines = ["# Repair after unannounced interaction-time changes", "",
             f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Horizon | Regime | Method | Certified gain | Lower bound | Alarms | Approved | Harmed |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['certified']:.1%} | {r['lower']:.1%} | "
                 f"{r['alarms']} | {r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        for gate, label in (("fallback_gate", "The certificate expiry gate"), ("recovery_gate", "The original recovery target"),
                            ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": comparisons}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_warm_repair.py", "online_warm_repair_study.py", "online_source_screen.py", "online_composition.py",
        "online_split_audit.py", "online_goal_repair.py", "online_repair.py", "registered_online.py", "online_replay.py",
        "online_screening.py", "online_event.py", "online_interventions.py", "ONLINE_WARM_REPAIR_PROTOCOL.md",
        ".github/workflows/warm-repair.yml", "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif", "online_warm_repair_tests"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Warm repair at the interaction-time shift", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

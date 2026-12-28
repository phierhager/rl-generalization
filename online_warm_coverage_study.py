"""Evaluate whether preserving productive cues improves timed recovery."""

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
from online_warm_coverage import FAMILIES, HORIZONS, METHODS, PROFILES, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case
from online_warm_repair_study import sources as warm_sources
from registered_online import Study


def normalized(policy, world, ceiling):
    value, actions = exact_evaluation(policy, world)
    if not actions.issubset(world.interface.protected):
        raise ValueError("a frozen controller uses a deployment-only action")
    return (value - REFERENCE_RETURN) / ceiling


def score(case):
    labels = {key: case[key] for key in ("family", "horizon", "seed", "regime")}
    world = make_world(labels["family"], labels["horizon"], labels["seed"])
    target = world.target(labels["regime"])
    fit_budget, source_budget, shift, recovery, repair_budget = PROFILES[case["smoke"]]
    initial = case["initial"]
    initial_steps = initial["candidate_steps"] + initial["reference_steps"] if initial else 0
    spent = case["fitted"] + case["source_screen"]["spent"] + initial_steps + case["padding"]
    if (spent != shift or case["switch_clock"] != shift or case["fallback_clock"] != shift
            or case["fitted"] != fit_budget or case["source_screen"]["spent"] > source_budget):
        raise ValueError("clock differs from the registered change point")
    previous_max = known_value(world) - REFERENCE_RETURN
    ceiling = known_value(target) - REFERENCE_RETURN
    if min(previous_max, ceiling) < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the normalization bound")
    prior = initial is not None and initial["bound"] > 0
    prior_harm = False
    if prior:
        motif = Motif.restore(case["source"])
        prior_harm = normalized(PhasePlan(motif.fallback, motif, ()), world, previous_max) < -1e-12
    rows = []
    for method in METHODS:
        arm = case["arms"][method]
        record, evidence, audit = (arm[key] for key in ("data", "renewal", "audit"))
        if identifier(record) != arm["policy_sha"]:
            raise ValueError("recovery policy hash differs from its manifest")
        confirmation = audit["candidate_steps"] + audit["reference_steps"] if audit else 0
        if evidence["spent"] > repair_budget or evidence["spent"] + confirmation > recovery:
            raise ValueError("recovery exceeds the assigned interaction budget")
        checks = evidence["checks"] + evidence["trials"]
        if evidence["spent"] != sum(1 + len(t["trace"]) for t in checks):
            raise ValueError("recovery has unaccounted interactions")
        gain = 0.0
        if record is not None:
            policy = PhasePlan.restore(record)
            if method == "coverage" and identifier(policy.pooled.record()) != identifier(case["source"]):
                supported = {identifier(t["trace"]) for t in checks if t["status"] == "productive"}
                if any(identifier(path) not in supported for _, path in policy.pooled.recipes):
                    raise ValueError("revised cue uses a route outside the protected evidence")
            gain = normalized(policy, target, ceiling)
        approved = audit is not None and audit["bound"] > 0
        rows.append(dict(**labels, method=method, selected_gain=gain, certified=gain if approved else 0.0,
                         prior_approved=prior, prior_harm=prior_harm, approved=approved, harm=approved and gain < -1e-12,
                         change_clock=spent, fallback_clock=case["fallback_clock"], repair_steps=evidence["spent"],
                         audit_steps=confirmation, alarms=evidence["alarm"] is not None,
                         uncovered=sum(trial["status"] == "uncovered" for trial in evidence["checks"]),
                         violations=evidence["violations"] + (audit["violations"] if audit else 0) + case["pre_violations"]))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[row["family"], int(row["horizon"]), row["regime"], row["method"]].append(row)
    n_cells = len(FAMILIES) * len(HORIZONS) * len(REGIMES)
    if not smoke and (len(cells) != n_cells * len(METHODS)
                      or any(len(group) != len(SEEDS) or {int(r["seed"]) for r in group} != set(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered draw")
    curves = []
    contrasts = []
    for (family, horizon, regime, method), group in sorted(cells.items()):
        scores = [float(r["certified"]) for r in group]
        n = len(group)
        prior = sum(yes(r["prior_approved"]) for r in group)
        prior_harm = sum(yes(r["prior_harm"]) for r in group)
        approved = sum(yes(r["approved"]) for r in group)
        harm = sum(yes(r["harm"]) for r in group)
        tail = ALPHA / (4 * n_cells * len(METHODS))
        curves.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=n,
                           gain=mean(scores), lower=mean_interval(scores, -1 / 3, 1, ALPHA / n_cells)[0],
                           approved=approved, harmed=harm, prior_approved=prior, prior_harmed=prior_harm,
                           prior_harm_upper=risk_interval(prior_harm, n, tail)[1],
                           prior_conditional_upper=risk_interval(prior_harm, prior, tail)[1],
                           harm_upper=risk_interval(harm, n, tail)[1], conditional_upper=risk_interval(harm, approved, tail)[1],
                           alarm_count=sum(yes(r["alarms"]) for r in group), uncovered=sum(int(r["uncovered"]) > 0 for r in group),
                           repair_steps=mean(int(r["repair_steps"]) for r in group), audit_steps=mean(int(r["audit_steps"]) for r in group)))
        if method == "coverage":
            previous = {r["seed"]: float(r["certified"]) for r in cells[family, horizon, regime, "direct"]}
            paired = [gain - previous[r["seed"]] for gain, r in zip(scores, group, strict=True)]
            contrasts.append(dict(family=family, horizon=horizon, regime=regime, lift=mean(paired),
                                  lower=mean_interval(paired, -4 / 3, 4 / 3, ALPHA / n_cells)[0]))
    proposed = [r for r in curves if r["method"] == "coverage"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   recovery_gate=None if smoke else all(r["lower"] >= 0.80 for r in proposed),
                   fallback_gate=None if smoke else all(0 <= int(r["fallback_clock"]) - int(r["change_clock"]) <= 256 for r in rows),
                   harm_gate=None if smoke else all(max(r[key] for key in ("prior_harm_upper", "prior_conditional_upper",
                                                                        "harm_upper", "conditional_upper")) <= 0.05 for r in proposed),
                   violations=sum(int(r["violations"]) for r in rows))
    lines = ["# Carrying forward productive routes during recovery", "",
             f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Horizon | Regime | Method | Certified gain | Lower bound | Approved | Harmed |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['gain']:.1%} | {r['lower']:.1%} | "
                 f"{r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        for gate, label in (("fallback_gate", "The certificate expiry gate"), ("recovery_gate", "The recovery gate"),
                            ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": contrasts}, summary, "\n".join(lines) + "\n"


def sources():
    results = warm_sources()
    for name in ("online_warm_coverage.py", "online_warm_coverage_study.py", "ONLINE_WARM_COVERAGE_PROTOCOL.md",
                 ".github/workflows/warm-coverage.yml"):
        results[name] = file_hash(ROOT / name)
    return results


STUDY = Study("Recovery with verified cue coverage", FAMILIES, HORIZONS, REGIMES,
              SEEDS, SMOKE_SEEDS, sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

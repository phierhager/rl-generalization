"""Test a repair rule that adapts its search to the observed failure location."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_study.__main__ import ROOT
from online_study.learning import ALPHA
from online_warm_adaptive import FAMILIES, HORIZONS, METHODS, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case
from online_warm_coverage_study import score as score_base
from online_warm_coverage_study import sources as coverage_sources
from registered_online import Study


def score(case):
    rows = score_base(case)
    for row in rows:
        row["decision"] = case["arms"][row["method"]]["renewal"].get("decision", "direct")
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[row["family"], int(row["horizon"]), row["regime"], row["method"]].append(row)
    cells_per_method = len(FAMILIES) * len(HORIZONS) * len(REGIMES)
    if not smoke and (len(cells) != cells_per_method * len(METHODS)
                      or any(len(group) != len(SEEDS) or {int(r["seed"]) for r in group} != set(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered draw")
    curves = []
    contrasts = []
    for (family, horizon, regime, method), group in sorted(cells.items()):
        values = [float(r["certified"]) for r in group]
        prior = sum(yes(r["prior_approved"]) for r in group)
        prior_harm = sum(yes(r["prior_harm"]) for r in group)
        approved = sum(yes(r["approved"]) for r in group)
        harm = sum(yes(r["harm"]) for r in group)
        tail = ALPHA / (4 * cells_per_method * len(METHODS))
        curves.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                           certified=mean(values), lower=mean_interval(values, -1 / 3, 1, ALPHA / cells_per_method)[0],
                           prior_approved=prior, prior_harmed=prior_harm, approved=approved, harmed=harm,
                           prior_harm_upper=risk_interval(prior_harm, len(group), tail)[1],
                           prior_conditional_upper=risk_interval(prior_harm, prior, tail)[1],
                           harm_upper=risk_interval(harm, len(group), tail)[1],
                           conditional_upper=risk_interval(harm, approved, tail)[1],
                           widened=sum(r["decision"] == "coverage" for r in group),
                           timing=sum(r["decision"] == "timing" for r in group),
                           repair_steps=mean(int(r["repair_steps"]) for r in group),
                           audit_steps=mean(int(r["audit_steps"]) for r in group)))
        if method == "coverage":
            reference = {r["seed"]: float(r["certified"]) for r in cells[family, horizon, regime, "direct"]}
            deltas = [v - reference[r["seed"]] for v, r in zip(values, group, strict=True)]
            contrasts.append(dict(family=family, horizon=horizon, regime=regime, lift=mean(deltas),
                                  lower=mean_interval(deltas, -4 / 3, 4 / 3, ALPHA / cells_per_method)[0]))
    adaptive = [r for r in curves if r["method"] == "coverage"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   recovery_gate=None if smoke else all(r["lower"] >= 0.80 for r in adaptive),
                   fallback_gate=None if smoke else all(0 <= int(r["fallback_clock"]) - int(r["change_clock"]) <= 256 for r in rows),
                   harm_gate=None if smoke else all(max(r[key] for key in ("prior_harm_upper", "prior_conditional_upper",
                                                                        "harm_upper", "conditional_upper")) <= 0.05 for r in adaptive),
                   violations=sum(int(r["violations"]) for r in rows))
    lines = ["# Adapting the repair search to the guard failure", "",
             f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.", "",
             "| Family | Horizon | Regime | Method | Certified gain | Lower bound | Approved | Harmed |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | "
                 f"{'adaptive' if r['method'] == 'coverage' else 'direct'} | {r['certified']:.1%} | {r['lower']:.1%} | "
                 f"{r['approved']} | {r['harmed']} |" for r in curves)
    if not smoke:
        for gate, label in (("fallback_gate", "The certificate expiry gate"), ("recovery_gate", "The recovery gate"),
                            ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": contrasts}, summary, "\n".join(lines) + "\n"


def sources():
    results = coverage_sources()
    for name in ("online_warm_adaptive.py", "online_warm_adaptive_study.py", "ONLINE_WARM_ADAPTIVE_PROTOCOL.md",
                 ".github/workflows/warm-adaptive.yml", "online_warm_adaptive_tests/test_adaptive.py", "online_repair_tests/test_repair.py"):
        results[name] = file_hash(ROOT / name)
    return results


STUDY = Study("Adaptive interaction-time repair", FAMILIES, HORIZONS, REGIMES,
              SEEDS, SMOKE_SEEDS, sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

"""Held-out test of motion reuse after the objective changes in FrozenLake."""

from collections import defaultdict
from dataclasses import asdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_external_goal_shift import RelocatedGoal, freeze, shifted
from online_external_lake import Spec, score as score_lake
from online_external_study import sources as transfer_sources
from online_study.__main__ import ROOT
from online_study.learning import ALPHA
from online_study.worlds import REFERENCE_RETURN
from registered_online import Study


FAMILIES = ("frozen_lake",)
HORIZONS = (100, 200)
REGIMES = ("deterministic", "moderate")
SEEDS = range(581000, 581512)
SMOKE_SEEDS = range(591000, 591001)
METHODS = ("fresh", "motion")


def spec_for(horizon, seed, regime):
    size = {100: 4, 200: 8}[horizon]
    return Spec(size, regime == "moderate", seed, generated=True, success_rate=0.85 if regime == "moderate" else 1.0)


def freeze_case(family, horizon, seed, regime, smoke):
    spec = spec_for(horizon, seed, regime)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, spec=asdict(spec), **freeze(spec))


def score(case):
    labels = {key: case[key] for key in ("family", "horizon", "seed", "regime")}
    original = spec_for(labels["horizon"], labels["seed"], labels["regime"])
    candidate = dict(case["target"])
    candidate["layout"] = tuple(candidate["layout"])
    target = RelocatedGoal(**candidate)
    if asdict(original) != case["spec"] or target != shifted(original) or case["old_goal_steps"] != 2048:
        raise ValueError("frozen layout or switch clock differs from the external protocol")
    rows = []
    for row in score_lake(target, case["arms"], 1024):
        if row["fit_steps"] != 512 or row["blocked"] or row["selected_value"] > row["oracle"] + 1e-10:
            raise ValueError("a recovery policy exceeds its interaction budget, action envelope, or oracle")
        receipt = case["arms"][row["method"]]
        rows.append(dict(row, **labels, oracle_gap=row["oracle"] - REFERENCE_RETURN, goals=receipt["goals"]))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[int(row["size"]), row["regime"], row["method"]].append(row)
    expected_cells = len(HORIZONS) * len(REGIMES) * len(METHODS)
    if not smoke and (len(cells) != expected_cells
                      or any(len(group) != len(SEEDS) or {int(r["seed"]) for r in group} != set(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered external recovery draw")
    curves = []
    contrasts = []
    for (size, regime, method), group in sorted(cells.items()):
        gaps = [float(r["oracle_gap"]) for r in group]
        gains = [float(r["certified"]) for r in group]
        approved = sum(yes(r["approved"]) for r in group)
        harm = sum(yes(r["harm"]) for r in group)
        target = [gain - 0.80 * gap for gain, gap in zip(gains, gaps, strict=True)]
        tail = ALPHA / (2 * expected_cells)
        curves.append(dict(size=size, regime=regime, method=method, draws=len(group), approvals=approved, harmed=harm,
                           selected_return=mean(float(r["selected_value"]) for r in group),
                           oracle_return=mean(gaps) + REFERENCE_RETURN, mean_gain=mean(gains),
                           goal_encounters=mean(int(r["goals"]) for r in group),
                           oracle_fraction=mean(gains) / mean(gaps) if mean(gaps) > 1e-12 else None,
                           recovery_lower=mean_interval(target, -0.85, 0.15, ALPHA / len(HORIZONS))[0],
                           harm_upper=risk_interval(harm, len(group), tail)[1],
                           conditional_upper=risk_interval(harm, approved, tail)[1]))
        if method == "motion":
            fresh = {r["seed"]: float(r["certified"]) for r in cells[size, regime, "fresh"]}
            improvements = [gain - fresh[r["seed"]] for gain, r in zip(gains, group, strict=True)]
            contrast = [gain - 0.05 * gap for gain, gap in zip(improvements, gaps, strict=True)]
            tail = ALPHA if (size, regime) == (8, "deterministic") else ALPHA / (len(HORIZONS) * len(REGIMES))
            contrasts.append(dict(size=size, regime=regime, mean_lift=mean(improvements),
                                  relative_lift=mean(improvements) / mean(gaps) if mean(gaps) > 1e-12 else None,
                                  lower=mean_interval(contrast, -1.0375, 1.0, tail)[0]))
    motion = [r for r in curves if r["method"] == "motion"]
    primary = next(r for r in contrasts if (r["size"], r["regime"]) == (8, "deterministic"))
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   deterministic_recovery_gate=None if smoke else all(r["recovery_lower"] >= 0 for r in motion if r["regime"] == "deterministic"),
                   motion_transfer_gate=None if smoke else primary["lower"] >= 0,
                   harm_gate=None if smoke else all(max(r["harm_upper"], r["conditional_upper"]) <= 0.05 for r in motion),
                   blocked=sum(int(r["blocked"]) for r in rows))
    lines = ["# Recovery after moving the goal in FrozenLake", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.",
             "", "| Size | Regime | Method | Certified gain | Oracle gain fraction | Approved | Harmed |",
             "| ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in curves:
        fraction = f"{r['oracle_fraction']:.1%}" if r["oracle_fraction"] is not None else "—"
        lines.append(f"| {r['size']} | {r['regime']} | {r['method']} | {r['mean_gain']:.3f} | {fraction} | "
                     f"{r['approvals']} | {r['harmed']} |")
    if not smoke:
        for gate, label in (("deterministic_recovery_gate", "The deterministic recovery gate"),
                            ("motion_transfer_gate", "The motion-transfer gate"), ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": contrasts}, summary, "\n".join(lines) + "\n"


def sources():
    result = transfer_sources()
    for name in ("online_external_goal_shift.py", "online_external_goal_study.py", "online_warm_repair.py",
                 "ONLINE_EXTERNAL_GOAL_PROTOCOL.md", ".github/workflows/external-goal.yml"):
        result[name] = file_hash(ROOT / name)
    return result


STUDY = Study("Independent Gymnasium goal recovery", FAMILIES, HORIZONS, REGIMES,
              SEEDS, SMOKE_SEEDS, sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

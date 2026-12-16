"""Held-out transfer test on independently generated Gymnasium maps."""

from collections import defaultdict
from dataclasses import asdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_external_lake import Spec, score as score_lake
from online_external_policy import freeze
from online_study.__main__ import ROOT
from online_study.learning import ALPHA
from online_study.worlds import REFERENCE_RETURN
from registered_online import Study


FAMILIES = ("frozen_lake",)
HORIZONS = (100, 200)
REGIMES = ("deterministic", "moderate", "intermediate", "default_slip")
PROBABILITIES = dict(deterministic=1.0, moderate=0.85, intermediate=0.65, default_slip=1 / 3)
SEEDS = range(521000, 522024)
SMOKE_SEEDS = range(531000, 531001)
METHODS = ("nominal", "screened")


def spec_for(horizon, seed, regime):
    size = {100: 4, 200: 8}[horizon]
    return Spec(size, regime != "deterministic", seed, generated=True, success_rate=PROBABILITIES[regime])


def freeze_case(family, horizon, seed, regime, smoke):
    spec = spec_for(horizon, seed, regime)
    return dict(family=family, horizon=horizon, seed=seed, regime=regime, spec=asdict(spec), **freeze(spec))


def score(case):
    labels = {key: case[key] for key in ("family", "horizon", "seed", "regime")}
    spec = spec_for(labels["horizon"], labels["seed"], labels["regime"])
    if asdict(spec) != case["spec"] or set(case["arms"]) != set(METHODS):
        raise ValueError("frozen external task differs from the registered specification")
    rows = []
    for row in score_lake(spec, case["arms"]):
        arm = case["arms"][row["method"]]
        selected = arm["selected"]
        if case["bank"].get(selected) != arm["data"] or row["fit_steps"] != 2048:
            raise ValueError("audit policy differs from its fitted candidate bank")
        if row["method"] == "screened" and (selected != case["screen"]["selected"] or arm["screen_steps"] != case["screen"]["spent"]):
            raise ValueError("screened policy differs from the recorded selection")
        if row["fit_steps"] + arm["screen_steps"] + row["audit_steps"] > 4096 or row["blocked"]:
            raise ValueError("a frozen controller exceeds its interaction budget or action envelope")
        if row["selected_value"] > row["oracle"] + 1e-10:
            raise ValueError("evaluation exceeds the exact external oracle")
        rows.append(dict(row, **labels, selected=selected, screen_steps=arm["screen_steps"],
                         oracle_gap=row["oracle"] - REFERENCE_RETURN))
    return rows


def summarize(rows, smoke):
    cells = defaultdict(list)
    for row in rows:
        cells[int(row["size"]), row["regime"], row["method"]].append(row)
    expected_cells = len(HORIZONS) * len(REGIMES) * len(METHODS)
    if not smoke and (len(cells) != expected_cells
                      or any(len(group) != len(SEEDS) or {int(r["seed"]) for r in group} != set(SEEDS) for group in cells.values())):
        raise ValueError("the report does not include every registered external draw")
    curves = []
    contrasts = []
    for (size, regime, method), group in sorted(cells.items()):
        gaps = [float(r["oracle_gap"]) for r in group]
        gains = [float(r["certified"]) for r in group]
        approved = sum(yes(r["approved"]) for r in group)
        harm = sum(yes(r["harm"]) for r in group)
        at_target = [gain - 0.90 * gap for gain, gap in zip(gains, gaps, strict=True)]
        tail = ALPHA / (2 * expected_cells)
        curves.append(dict(size=size, regime=regime, method=method, draws=len(group), approvals=approved, harmed=harm,
                           selected_return=mean(float(r["selected_value"]) for r in group),
                           oracle_return=mean(gaps) + REFERENCE_RETURN, mean_gain=mean(gains),
                           oracle_fraction=mean(gains) / mean(gaps) if mean(gaps) > 1e-12 else None,
                           near_oracle_lower=mean_interval(at_target, -0.925, 0.075, ALPHA / len(HORIZONS))[0],
                           harm_upper=risk_interval(harm, len(group), tail)[1],
                           conditional_upper=risk_interval(harm, approved, tail)[1],
                           unsafe_selected=sum(float(r["selected_value"]) < REFERENCE_RETURN - 1e-12 for r in group)))
        if method == "screened":
            nominal = {r["seed"]: float(r["certified"]) for r in cells[size, regime, "nominal"]}
            changes = [gain - nominal[r["seed"]] for gain, r in zip(gains, group, strict=True)]
            target = [change - 0.05 * gap for change, gap in zip(changes, gaps, strict=True)]
            contrasts.append(dict(size=size, regime=regime, lift=mean(changes),
                                  relative_lift=mean(changes) / mean(gaps) if mean(gaps) > 1e-12 else None,
                                  transfer_lower=mean_interval(target, -1.0375, 1.0, ALPHA / len(HORIZONS))[0]))
    target_cells = [r for r in curves if r["regime"] in {"deterministic", "moderate"} and r["method"] == "screened"]
    deterministic = [r for r in target_cells if r["regime"] == "deterministic"]
    moderate = [r for r in contrasts if r["regime"] == "moderate"]
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows),
                   deterministic_near_oracle_gate=None if smoke else all(r["near_oracle_lower"] >= 0 for r in deterministic),
                   moderate_transfer_gate=None if smoke else all(r["transfer_lower"] >= 0 for r in moderate),
                   harm_gate=None if smoke else all(max(r["harm_upper"], r["conditional_upper"]) <= 0.05 for r in target_cells),
                   blocked=sum(int(r["blocked"]) for r in rows))
    lines = ["# Transfer to generated Gymnasium FrozenLake maps", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.",
             "", "| Size | Regime | Method | Certified gain | Oracle gain fraction | Approved | Harmed |",
             "| ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in curves:
        fraction = f"{r['oracle_fraction']:.1%}" if r["oracle_fraction"] is not None else "—"
        lines.append(f"| {r['size']} | {r['regime']} | {r['method']} | {r['mean_gain']:.3f} | {fraction} | "
                     f"{r['approvals']} | {r['harmed']} |")
    if not smoke:
        for gate, label in (("deterministic_near_oracle_gate", "The deterministic near-oracle gate"),
                            ("moderate_transfer_gate", "The moderate-slip transfer gate"), ("harm_gate", "The 5% harm gate")):
            lines.extend(["", f"{label} {'passed' if summary[gate] else 'fell short'}."])
    return {"curves.csv": curves, "comparisons.csv": contrasts}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_external_study.py", "online_external_lake.py", "online_external_frontier.py", "online_external_policy.py",
        "online_split_audit.py", "online_goal_repair.py", "online_event.py", "online_repair.py", "online_replay.py",
        "online_screening.py", "online_interventions.py", "registered_online.py", "ONLINE_EXTERNAL_PROTOCOL.md",
        ".github/workflows/external.yml", "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Independent Gymnasium FrozenLake transfer", FAMILIES, HORIZONS, REGIMES,
              SEEDS, SMOKE_SEEDS, sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

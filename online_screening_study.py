"""Evaluate whether fresh paired returns improve selection from a frozen bank."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_screening import FAMILIES, HORIZONS, METHODS, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case, restore, task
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
    ranking = case["ranking"]
    if identifier(dict(bank=bank, ranking=ranking)) != case["bank_sha"] or set(ranking) != set(bank):
        raise ValueError("frozen bank or ranking differs from its manifest")
    values = {}
    for name in ranking:
        controller = restore(name, bank[name], labels["horizon"])
        value, actions = exact_evaluation(controller, world)
        if not actions.issubset(world.interface.protected):
            raise ValueError("screening candidate uses a deployment-only action")
        values[name] = (value - REFERENCE_RETURN) / oracle_gain
    highest = max(values.values())
    screen = case["screen"]
    budget = case["confirmations"]["forecast_full"]["allowance"]
    rows = []
    for method in METHODS:
        entry = case["confirmations"][method]
        full = method == "forecast_full"
        choice = screen["selected"] if method == "return_screen" else ranking[0]
        if entry["choice"] != choice or entry["allowance"] != budget - (0 if full else screen["spent"]):
            raise ValueError("candidate selection or confirmation budget differs from its assigned rule")
        trial = entry["trial"]
        if trial["spent"] > entry["allowance"]:
            raise ValueError("confirmation exceeds the assigned interaction budget")
        approved = trial["bound"] > 0
        selected = values[choice]
        certified = selected if approved else 0.0
        rows.append(dict(**labels, method=method, selected=choice, candidates=len(values),
                         best=highest, selected_gain=selected, certified=certified,
                         proposal_loss=1.0 - highest, selection_regret=highest - selected,
                         confirmation_loss=selected - certified, approved=approved,
                         harm=approved and selected < -1e-12, optimal_in_bank=highest - selected < 1e-12,
                         screen_steps=screen["spent"] if not full else 0,
                         actual_screen_pairs=sum(len(items) for items in screen["pairs"].values()) if not full else 0,
                         confirmation_steps=trial["spent"], confirmation_pairs=len(trial["pairs"]),
                         violations=case["violations"] + trial["violations"] + (0 if full else screen["violations"])))
    return rows


def summarize(rows, smoke):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["horizon"], row["regime"], row["method"]].append(row)
    aggregates = []
    comparisons = []
    primary_cells = len(FAMILIES) * len(HORIZONS)
    for (family, horizon, regime, method), group in sorted(groups.items()):
        approvals = sum(yes(row["approved"]) for row in group)
        harms = sum(yes(row["harm"]) for row in group)
        tail = ALPHA / (2 * len(groups))
        aggregates.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                               approved=approvals, harmed=harms,
                               unconditional_upper=risk_interval(harms, len(group), tail)[1],
                               conditional_upper=risk_interval(harms, approvals, tail)[1],
                               optimal_rate=mean(yes(row["optimal_in_bank"]) for row in group),
                               **{field: mean(float(row[field]) for row in group) for field in (
                                   "candidates", "proposal_loss", "selection_regret", "confirmation_loss", "certified",
                                   "screen_steps", "actual_screen_pairs", "confirmation_steps", "confirmation_pairs")}))
        if method != "return_screen":
            continue
        full = {row["seed"]: row for row in groups[family, horizon, regime, "forecast_full"]}
        matched = {row["seed"]: row for row in groups[family, horizon, regime, "forecast_matched"]}
        reductions = [float(full[row["seed"]]["selection_regret"]) - float(row["selection_regret"]) for row in group]
        lower = mean_interval(reductions, -4 / 3, 4 / 3, ALPHA / primary_cells)[0]
        gain = mean(float(row["certified"]) - float(full[row["seed"]]["certified"]) for row in group)
        gain_matched = mean(float(row["certified"]) - float(matched[row["seed"]]["certified"]) for row in group)
        comparisons.append(dict(family=family, horizon=horizon, regime=regime, draws=len(group),
                                selection_lift=mean(reductions), lower=lower,
                                certified_lift_full=gain, certified_lift_matched=gain_matched))
    primary = [row for row in comparisons if row["regime"] == "response_change"]
    gate = None if smoke else all(row["lower"] >= 0.05 for row in primary)
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows), candidate_gate=gate,
                   violations=sum(int(row["violations"]) for row in rows))
    lines = ["# Screening frozen controllers", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.",
             "", "| Family | Horizon | Regime | Selection lift | Lower bound | Certified lift vs full audit | "
             "Certified lift vs matched audit |", "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['selection_lift']:+.3f} | {r['lower']:+.3f} | "
                 f"{r['certified_lift_full']:+.3f} | {r['certified_lift_matched']:+.3f} |" for r in comparisons)
    if gate is not None:
        lines.extend(["", f"The changed-regime selection gate {'passed' if gate else 'fell short'}."])
    lines.extend(["", "| Family | Horizon | Regime | Method | Certified gain | Approved | Harmed | Conditional harm upper |",
                  "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |"])
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['certified']:.1%} | "
                 f"{r['approved']} | {r['harmed']} | {r['conditional_upper']:.1%} |" for r in aggregates)
    return {"curves.csv": aggregates, "comparisons.csv": comparisons}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_screening.py", "online_screening_study.py", "registered_online.py", "online_event.py",
        "online_interventions.py", "ONLINE_SCREENING_PROTOCOL.md", ".github/workflows/screening.yml",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Frozen-controller screening", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

"""Score landmark discovery, screening, and confirmation on held-out draws."""

from collections import defaultdict
from statistics import mean

from confirmatory.report import mean_interval, risk_interval, yes
from confirmatory.study import file_hash
from online_event import exact_evaluation
from online_replay import FAMILIES, HORIZONS, METHODS, REGIMES, SEEDS, SMOKE_SEEDS, freeze_case, restore, task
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
    rows = []
    for method, arm in case["arms"].items():
        if identifier(arm["bank"]) != arm["bank_sha"]:
            raise ValueError("frozen bank differs from its manifest")
        values = {}
        for name, data in arm["bank"].items():
            value, actions = exact_evaluation(restore(name, data, labels["horizon"]), world)
            if not actions.issubset(world.interface.protected):
                raise ValueError("candidate uses a deployment-only action")
            values[name] = (value - REFERENCE_RETURN) / oracle_gain
        screen, audit = arm["screen"], arm["audit"]
        if audit["spent"] > arm["confirmation_allowance"]:
            raise ValueError("confirmation exceeds the assigned interaction budget")
        best = max(0.0, *values.values())
        selected = values[screen["selected"]]
        approved = audit["bound"] > 0
        certified = selected if approved else 0.0
        rows.append(dict(**labels, method=method, selected=screen["selected"], best=best,
                         selected_gain=selected, certified=certified, near_oracle_bank=best >= 0.9 - 1e-12,
                         near_oracle_certified=certified >= 0.9 - 1e-12,
                         approved=approved, harm=approved and selected < -1e-12,
                         first_delivery=arm["first_delivery"], deliveries=arm["deliveries"],
                         replays=arm["replays"], verified_prefixes=arm["verified_prefixes"],
                         probes=arm["probes"], screen_steps=screen["spent"],
                         confirmation_steps=audit["spent"], confirmation_pairs=len(audit["pairs"]),
                         violations=arm["violations"] + screen["violations"] + audit["violations"]))
    return rows


def summarize(rows, smoke):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["horizon"], row["regime"], row["method"]].append(row)
    aggregates = []
    comparisons = []
    for (family, horizon, regime, method), group in sorted(groups.items()):
        approvals = sum(yes(row["approved"]) for row in group)
        harms = sum(yes(row["harm"]) for row in group)
        tail = ALPHA / (2 * len(groups))
        aggregates.append(dict(family=family, horizon=horizon, regime=regime, method=method, draws=len(group),
                               approved=approvals, harmed=harms,
                               unconditional_upper=risk_interval(harms, len(group), tail)[1],
                               conditional_upper=risk_interval(harms, approvals, tail)[1],
                               near_oracle_bank=sum(yes(row["near_oracle_bank"]) for row in group),
                               near_oracle_certified=sum(yes(row["near_oracle_certified"]) for row in group),
                               first_delivery_capped=mean(int(row["first_delivery"] or row["probes"]) for row in group),
                               **{field: mean(float(row[field]) for row in group) for field in (
                                   "best", "selected_gain", "certified", "deliveries", "replays", "verified_prefixes",
                                   "screen_steps", "confirmation_steps", "confirmation_pairs")}))
        if method != "replay":
            continue
        for control in ("directed", "short_episodes"):
            paired = {row["seed"]: row for row in groups[family, horizon, regime, control]}
            contrasts = [float(row["best"]) - float(paired[row["seed"]]["best"]) for row in group]
            lower = mean_interval(contrasts, -1.0, 1.0, ALPHA / (2 * len(FAMILIES)))[0]
            gain = mean(float(row["certified"]) - float(paired[row["seed"]]["certified"]) for row in group)
            comparisons.append(dict(family=family, horizon=horizon, regime=regime, comparator=control,
                                    draws=len(group), bank_lift=mean(contrasts), lower=lower, certified_lift=gain))
    primary = [row for row in comparisons if row["regime"] == "stationary" and str(row["horizon"]) == "128"
               and row["comparator"] == "directed"]
    gate = None if smoke else all(row["lower"] >= 0.10 for row in primary)
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows), candidate_gate=gate,
                   violations=sum(int(row["violations"]) for row in rows))
    lines = ["# Exploration by replaying observed prefixes", "", f"Profile **{summary['profile']}**. Scored {len(rows):,} arms.",
             "", "| Family | Horizon | Regime | Comparator | Proposal lift | Lower bound | Certified lift |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['comparator']} | {r['bank_lift']:+.3f} | "
                 f"{r['lower']:+.3f} | {r['certified_lift']:+.3f} |" for r in comparisons)
    if gate is not None:
        lines.extend(["", f"The stationary horizon-128 proposal gate {'passed' if gate else 'fell short'}."])
    lines.extend(["", "| Family | Horizon | Regime | Method | Certified gain | Approved | Harmed | Conditional harm upper |",
                  "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |"])
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['method']} | {r['certified']:.1%} | "
                 f"{r['approved']} | {r['harmed']} | {r['conditional_upper']:.1%} |" for r in aggregates)
    return {"curves.csv": aggregates, "comparisons.csv": comparisons}, summary, "\n".join(lines) + "\n"


def sources():
    paths = [ROOT / name for name in (
        "online_replay.py", "online_replay_study.py", "registered_online.py", "online_screening.py", "online_event.py",
        "online_interventions.py", "ONLINE_REPLAY_PROTOCOL.md", ".github/workflows/replay.yml",
        "confirmatory/report.py", "confirmatory/study.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


STUDY = Study("Protected prefix replay", FAMILIES, HORIZONS, REGIMES, SEEDS, SMOKE_SEEDS,
              sources, freeze_case, score, summarize)


if __name__ == "__main__":
    STUDY.cli()

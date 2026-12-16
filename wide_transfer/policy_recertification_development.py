"""Select and independently recheck an earlier certified policy in the current law."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.bank_headroom_study import PANELS, sealed_draws
from wide_transfer.continual_evaluation import RECOVERY
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.replanning_fit import restore
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials


OFFSETS = (5, 13, 21, 29)
ARMS = ("recent_slot", "historical_slot")
SLOTS = 4
RESETS = 24


def shortlist(learned, boundary, checkpoint):
    recent = [ticket_at(learned["tickets"], checkpoint)]
    archive = []
    for cycle in reversed(learned["cycles"]):
        if boundary <= cycle["start"] <= cycle["finish"] <= checkpoint and cycle.get("bank"):
            recent.extend((cycle["policy"], *cycle["bank"].values()))
        if cycle["finish"] <= boundary and cycle["proof"]["bound"] > 0:
            archive.append((cycle["proof"]["bound"], cycle["policy"]))
    recent = list(dict.fromkeys(key for key in recent if key is not None))
    latest = tuple((recent + [None] * SLOTS)[:SLOTS])
    archival = next((key for _, key in sorted(archive, reverse=True) if key not in latest), latest[-1])
    return latest, (*latest[:-1], archival)


def at_midpoint(row):
    switch = row["switch"]
    return shortlist(row["learner"], switch, switch + RECOVERY // 2)


def case(family, row):
    panel = PANELS[family].PANEL
    mode, draw = row["regime"], row["draw"]
    horizon, floor = panel.families[family].horizon, panel.families[family].baseline
    records = row["learner"]["records"]
    latest, with_history = at_midpoint(row)

    def source(stage):
        return panel.construct(family, mode, 0, f"recertification-{stage}:{panel.namespace}:{family}:{draw}")

    def evaluate(candidate, stage, resets):
        values, spent = [], 0
        for reset in range(resets):
            world = source(f"{stage}-{reset}")
            try:
                values.append(episode(CheckedTrials(world), horizon + 1, candidate).returned)
                if world.blocked:
                    raise ValueError("candidate evaluation exceeded the registered action interface")
                spent += world.spent
            finally:
                world.close()
        return mean(values), spent

    reference = DeadlineController(Controller(Representation(), FALLBACK))
    repetitions = BUDGET.screen // (SLOTS * (horizon + 1))
    if not repetitions:
        raise ValueError("the protected screening budget must cover each slot")
    for arm, bank in zip(ARMS, (latest, with_history), strict=True):
        policies = [reference if key is None else restore(records[key], horizon) for key in bank]
        ranked = [evaluate(policy, "screen", repetitions) for policy in policies]
        chosen = max(range(len(ranked)), key=lambda slot: ranked[slot][0])
        candidate = policies[chosen]
        audit = source("audit")
        try:
            proof = normalized_audit(audit, candidate, reference, BUDGET.renew, 1, 0.0)
            approved = proof["bound"] > 0
            cost = audit.spent + sum(spent for _, spent in ranked)
            if audit.blocked or cost > RECOVERY // 2:
                raise ValueError("the checkpoint replay exceeded its remaining interaction budget")
        finally:
            audit.close()
        value, _ = evaluate(candidate, "assessment", RESETS)
        historical = arm == "historical_slot" and chosen == SLOTS - 1 and bank != latest
        yield dict(family=family, regime=mode, draw=draw, arm=arm, alternatives=len(set(bank) - {None}),
                   differs=with_history != latest, slot=chosen, historical_selected=historical,
                   historical_certified=historical and approved, approved=approved, interactions=cost,
                   assessment=value, released=value if approved else floor, original=row["checkpoints"][str(RECOVERY)]["value"])


def study(family, directory, output):
    rows = [row for draw in sealed_draws(family, directory, OFFSETS) if draw["regime"] != "stationary"
            for row in case(family, draw)]
    rows.sort(key=lambda row: (REGIMES.index(row["regime"]), row["draw"], ARMS.index(row["arm"])))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES[1:]:
        for arm in ARMS:
            group = [row for row in rows if (row["regime"], row["arm"]) == (regime, arm)]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                              **{field: sum(row[field] for row in group) for field in
                                 ("differs", "historical_selected", "historical_certified", "approved")},
                              **{field: mean(row[field] for row in group) for field in
                                 ("alternatives", "interactions", "assessment", "released", "original")}))
    write_csv(output / "policy-recertification.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PANELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.input, args.output)

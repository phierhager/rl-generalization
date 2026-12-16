"""Count which discovery, release, and repair stages each sealed draw reached."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from wide_transfer import continual_study, repeated_action_study, structured_study
from wide_transfer.continual_evaluation import EARLY, TOTAL
from wide_transfer.study import ticket_at


PANELS = {"continual": continual_study, "structured": structured_study, "repeated": repeated_action_study}


def trace(row, baseline):
    learned, switch, cutoff = row["learner"], row["switch"], row["cutoff"]
    cycles, tickets = learned["cycles"], learned["tickets"]
    exposure = ticket_at(tickets, switch) is not None
    stages = row["mechanism"]
    initial = stages["initial"]
    fitted = [cycle for cycle in cycles if "bank" in cycle and switch <= cycle["start"] < cutoff]
    complete = [cycle for cycle in fitted if cycle["finish"] <= cutoff]
    successful = [cycle for cycle in complete if cycle["proof"]["bound"] > 0]
    alarms = [alarm for alarm in learned["alarms"] if switch < alarm["time"] <= cutoff]
    early = next((alarm for alarm in alarms if alarm["time"] <= switch + EARLY), None)
    monitor = Counter(alarm["stage"] for alarm in alarms)
    margin = baseline + 0.10 * (1 - baseline)
    value = row["checkpoints"][str(cutoff - switch)]["value"]
    return dict(draw=row["draw"], family=row["family"], regime=row["regime"],
                discovery=initial is not None and initial["goals"] > 0,
                useful_initial_bank=initial is not None and initial["bank_value"] >= margin,
                useful_initial_selection=initial is not None and initial["selected_value"] >= margin,
                initial_audit_positive=initial is not None and initial["certified"],
                initial_live=learned["initial"] is not None, live_at_change=exposure,
                exposed_early_alarm=exposure and early is not None, early_alarm=early is not None,
                any_guard_alarm=monitor["guard"] > 0, any_distribution_alarm=monitor["distribution"] > 0,
                any_return_alarm=monitor["return"] > 0, any_envelope_alarm=monitor["envelope"] > 0,
                post_fit_started=bool(fitted), post_fit_finished=bool(complete),
                incumbent_recertified=any(cycle["selected"] == "incumbent" for cycle in successful),
                transported=any(cycle["selected"] == "transport" for cycle in successful),
                fresh_fit_certified=any(cycle["selected"] not in ("incumbent", "transport") and not cycle.get("upgrade")
                                        for cycle in successful),
                upgrade_certified=any(cycle.get("upgrade", False) for cycle in successful),
                fresh_renewal=stages["rolling"], recovery_live=ticket_at(tickets, cutoff) is not None,
                recovery_useful=value >= margin, active_clock=stages["active_clock"])


def analyze(panel, family, directory, output):
    digest, found = panel.lock(), set()
    groups, metrics = defaultdict(list), defaultdict(list)
    spec = panel.FAMILIES[family]
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified shard {path.name}")
        for row in rows:
            key = row["family"], row["regime"], row["draw"]
            if key in found or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]:
                raise ValueError(f"duplicate or invalid draw {key}")
            found.add(key)
            groups[row["regime"]].append(trace(row, spec.baseline))
            del row["learner"]
            metrics[row["regime"]].append(row)
    expected = {(family, regime, draw) for regime in panel.regimes(family)
                for draw in range(panel.DRAW_BASE, panel.DRAW_BASE + panel.DRAWS)}
    if found != expected:
        raise ValueError(f"incomplete draw set for {family}")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", [panel.PANEL.aggregate(family, regime, rows) for regime, rows in metrics.items()])
    write_csv(output / "draws.csv", [row for rows in groups.values() for row in rows])
    summary = []
    for regime, rows in groups.items():
        counts = {field: sum(row[field] for row in rows) for field, value in rows[0].items() if isinstance(value, bool)}
        summary.append(dict(family=family, regime=regime, draws=len(rows), active_clock=mean(r["active_clock"] for r in rows),
                            **counts))
    write_csv(output / "attribution.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    panel = PANELS[args.panel]
    if args.family not in panel.FAMILIES:
        parser.error("family does not belong to this panel")
    analyze(panel, args.family, args.input, args.output)

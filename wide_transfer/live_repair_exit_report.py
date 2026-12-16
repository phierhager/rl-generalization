"""Attribute the first withdrawal after a fresh post-edit gain certificate."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.live_renewal_attribution import STOP_STAGES, analytic_margin
from wide_transfer.live_response_learner import ATTEMPT_OFFSET
from wide_transfer.monitored_stage_counts import PANELS, verified_family
from wide_transfer.study import ticket_at


def describe(row, floor):
    learner, edit, cutoff = row["learner"], row["switch"], row["cutoff"]
    proof = next((c for c in learner["cycles"] if c.get("bank") and edit <= c["start"] <= c["finish"] <= cutoff
                  and c["proof"]["bound"] > 0), None)
    tickets = learner["tickets"]
    record = dict(draw=row["draw"], proof_delay=None, first_live=None, exit=None, lease_time=None, returned=None,
                  same_live_at_cutoff=False, any_live_at_cutoff=ticket_at(tickets, cutoff) is not None,
                  positive_bound_on_exit=False)
    if proof is None:
        return record
    record["proof_delay"] = proof["finish"] - edit
    key = proof["policy"]
    record["same_live_at_cutoff"] = ticket_at(tickets, cutoff) == key
    first = next((index for index, entry in enumerate(tickets)
                  if proof["finish"] <= entry["start"] <= cutoff and entry["policy"] == key and entry["returns"]), None)
    if first is None:
        return dict(record, exit="never_live")

    start = tickets[first]["start"]
    last = tickets[first]
    successor = None
    for entry in tickets[first + 1:]:
        if entry["start"] > last["end"] or entry["policy"] != key or not entry["returns"]:
            successor = entry
            break
        last = entry
    if last["end"] > cutoff:
        exit_stage = "active_at_cutoff"
    else:
        alarms = [event for event in learner["alarms"] if event["stage"] in STOP_STAGES
                  and last["start"] < event["time"] <= last["end"]]
        alarm = min(alarms, key=lambda event: event["time"], default=None)
        if alarm is not None:
            exit_stage = alarm["stage"]
        elif successor is not None and successor["start"] == last["end"]:
            exit_stage = "replaced"
        else:
            exit_stage = "lease_end_without_alarm"
    numerically_positive = (exit_stage == "return" and
                            analytic_margin(last["returns"], floor, ATTEMPT_OFFSET + TOTAL) > 0)
    return dict(record, first_live=start - edit, exit=exit_stage, lease_time=min(cutoff, last["end"]) - start,
                returned=mean(last["returns"]), positive_bound_on_exit=numerically_positive)


def report(panel, family, source, output):
    study, draws = PANELS[panel]
    spec = study.FAMILIES[family]
    if not spec.qualified:
        raise ValueError("post-edit repair attribution requires a qualifying family")
    groups = verified_family(study, draws, family, source, describe)
    cells = []
    for mode, rows in groups.items():
        positive = [row for row in rows if row["proof_delay"] is not None]
        active = [row for row in positive if row["first_live"] is not None]
        stages = (*STOP_STAGES, "never_live", "active_at_cutoff", "replaced", "lease_end_without_alarm")
        counts = {stage: sum(row["exit"] == stage for row in positive) for stage in stages}
        if sum(counts.values()) != len(positive):
            raise ValueError("the exit categories did not reconcile with repaired draws")
        cells.append(dict(panel=panel, family=family, regime=mode, draws=len(rows), fresh_proof=len(positive),
                          first_live=len(active), same_live_at_cutoff=sum(r["same_live_at_cutoff"] for r in rows),
                          any_live_at_cutoff=sum(r["any_live_at_cutoff"] for r in rows),
                          analytic_positive_return_exit=sum(r["positive_bound_on_exit"] for r in active),
                          mean_delay_to_proof=mean(r["proof_delay"] for r in positive) if positive else None,
                          mean_live_interactions=mean(r["lease_time"] for r in active) if active else None, **counts))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "repair-exits.csv", cells)
    write_csv(output / "draws.csv", [dict(panel=panel, family=family, regime=mode, **row)
                                    for mode, rows in groups.items() for row in rows])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.panel, args.family, args.input, args.output)

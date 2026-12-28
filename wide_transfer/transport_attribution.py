"""Locate which repair stages were reached in the sealed action-change draws."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from wide_transfer import transport_study
from wide_transfer.study import ticket_at
from wide_transfer.transport_panel import regimes


FAMILIES = ("finger", "taxi")


def summarize_path(row):
    learned, cutoff, switch = row["learner"], row["cutoff"], row["switch"]
    cycles, tickets = learned["cycles"], learned["tickets"]
    entered = [cycle for cycle in cycles if switch <= cycle["start"] < cutoff]
    complete = [cycle for cycle in entered if cycle["finish"] <= cutoff]
    entered_tests = [test for cycle in entered for test in cycle.get("response_tests", ())]
    complete_tests = [test for cycle in complete for test in cycle.get("response_tests", ())]
    after_alarm = [alarm for alarm in learned["alarms"] if switch < alarm["time"] <= cutoff]
    return dict(family=row["family"], draw=row["draw"], initial=learned["initial"] is not None,
                live_at_switch=ticket_at(tickets, switch) is not None,
                live_at_recovery=ticket_at(tickets, cutoff) is not None,
                observed_alarm=bool(after_alarm), post_fit_started=any("bank" in cycle for cycle in entered),
                post_fit_completed=any("bank" in cycle for cycle in complete),
                incumbent_in_started_cycle=any(test["candidate"] == "incumbent" for test in entered_tests),
                incumbent_in_completed_cycle=any(test["candidate"] == "incumbent" for test in complete_tests),
                transport_in_started_cycle=any(test["candidate"] == "transport" for test in entered_tests),
                transport_in_completed_cycle=any(test["candidate"] == "transport" for test in complete_tests),
                transport_release=any(cycle.get("selected") == "transport" and cycle["proof"]["bound"] > 0
                                      for cycle in complete),
                active_clock=row["mechanism"]["active_clock"])


def analyze(family, directory, output):
    digest = transport_study.lock()
    base = transport_study.DRAW_BASE
    all_draws, results = set(), []
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=digest, rows=len(rows)):
            raise ValueError(f"unverified fifth-panel shard: {path.name}")
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity in all_draws or row["learner"]["spent"] != transport_study.TOTAL or row["learner"]["blocked"]:
                raise ValueError(f"invalid fifth-panel draw: {identity}")
            all_draws.add(identity)
            if row["regime"] == "actions":
                results.append(summarize_path(row))
    expected = {(family, regime, draw) for regime in regimes(family) for draw in range(base, base + transport_study.DRAWS)}
    if all_draws != expected:
        raise ValueError("fifth-panel source family is incomplete")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", results)
    counts = {field: sum(row[field] for row in results) for field, value in results[0].items() if isinstance(value, bool)}
    write_csv(output / "attribution.csv", [dict(family=family, draws=len(results), active_clock=mean(r["active_clock"] for r in results),
                                                **counts)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.family, args.input, args.output)

"""Attribute blind alarms, operational harm, and independent recovery."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import monitored_composition_panel as design
from wide_transfer.monitored_composition_study import matrix, validate
from wide_transfer.monitored_composition_transfer import ARMS, LIVE_PROBABILITY
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.role_averaged_harm import upper_harm
from wide_transfer.study import ALPHA_HARM
from wide_transfer.triggered_audit_transfer import PHASES


def original_groups(source):
    seal = design.lock()
    paths = list(source.rglob("*.jsonl.gz"))
    jobs = matrix(design)["include"]
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in jobs}
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError("the diagnostic requires every original qualification shard")
    groups = defaultdict(list)
    for path in paths:
        _, rows = verified_shard(path, seal)
        family, index = path.name.removesuffix(".jsonl.gz").rsplit("-", 1)
        roster = {(family, law, draw) for law in design.regimes(family)
                  for draw in design.DRAWS[int(index)::design.SHARDS[family]]}
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in roster:
                raise ValueError(f"unexpected or duplicate qualification identity {identity}")
            roster.remove(identity)
            validate(design.PANEL, row, identity)
            if design.FAMILIES[family].qualified:
                groups[identity[:2]].append(row)
        if roster:
            raise ValueError(f"the original shard {path.name} is incomplete")
    return groups


def report(source, output):
    results = []
    for (family, regime), rows in sorted(original_groups(source).items()):
        for name in ARMS:
            arms = [row["arms"][name] for row in rows]
            for phase, offset in zip(PHASES, range(len(PHASES)), strict=True):
                limit = [row["clocks"][offset] for row in rows]
                alarms = [next((event for event in arm["alarms"] if row["switch"] <= event["time"] <= clock), None)
                          for row, clock, arm in zip(rows, limit, arms, strict=True)]
                delays = [alarm["time"] - row["switch"] for row, alarm in zip(rows, alarms, strict=True) if alarm]
                repairs = [arm["repair"] for row, clock, arm in zip(rows, limit, arms, strict=True)
                           if arm["repair"] is not None and row["switch"] <= arm["repair"]["start"]
                           and arm["repair"]["finish"] <= clock]
                operational = [sum(row["switch"] <= time <= clock for time in arm["live_losses"])
                               for row, clock, arm in zip(rows, limit, arms, strict=True)]
                raw_events = [sum(event["cause"] == "raw_loss" and event["time"] <= clock for event in arm["alarms"])
                              for clock, arm in zip(limit, arms, strict=True)]
                tail = ALPHA_HARM / (5 * len(ARMS) * len(PHASES) * design.PANEL.qualifying)
                averaged = upper_harm(raw_events, LIVE_PROBABILITY, 2, tail) if name == ARMS[1] else None
                results.append(dict(
                    family=family, regime=regime, arm=name, phase=phase, draws=len(rows),
                    initial_lease=sum(arm["initial"] is not None for arm in arms),
                    post_edit_alarms=len(delays),
                    prompt_alarms=sum(delay <= 1024 for delay in delays),
                    first_operational_alarms=sum(alarm is not None and alarm["operational"] for alarm in alarms),
                    first_raw_loss_alarms=sum(alarm is not None and alarm["cause"] == "raw_loss" for alarm in alarms),
                    median_detection_delay=median(delays) if delays else None,
                    recertification_audits=len(repairs), recertified=sum(repair["approved"] for repair in repairs),
                    mean_recertification_audit_interactions=mean(repair["finish"] - repair["start"] for repair in repairs) if repairs else None,
                    draws_with_post_edit_operational_loss=sum(count > 0 for count in operational),
                    post_edit_operational_losses=sum(operational),
                    role_averaged_operational_harm=averaged.mean if averaged else None,
                    role_averaged_operational_harm_upper=averaged.upper if averaged else None,
                ))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))

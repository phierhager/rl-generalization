"""Report conditional stage frequencies from a complete frozen native family."""

import argparse
from itertools import combinations
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_split_audit import lower_mean
from online_study.__main__ import read_records
from wide_transfer import available_feedback_study, certified_feedback_study, knapsack_available_study
from wide_transfer import live_response_study, partial_repair_study
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, MIDDLE, RECOVERY, TOTAL
from wide_transfer.live_response_mechanisms import ALARMS
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import ticket_at, upper_binomial


PANELS = {
    "live_response": (live_response_study, range(live_response_study.DRAW_BASE,
                                                 live_response_study.DRAW_BASE + live_response_study.DRAWS)),
    "certified_feedback": (certified_feedback_study, range(certified_feedback_study.DRAW_BASE,
                                                           certified_feedback_study.DRAW_BASE + certified_feedback_study.DRAWS)),
    "available_feedback": (available_feedback_study, available_feedback_study.QUALIFICATION_DRAWS),
    "knapsack_available": (knapsack_available_study, knapsack_available_study.DRAWS),
    "partial_repair": (partial_repair_study, partial_repair_study.QUALIFICATION_DRAWS),
}
CHECKPOINT_PAIRS = tuple(combinations((EARLY, MIDDLE, RECOVERY), 2))


def checkpoint_history(row, floor):
    checkpoints = {}
    for delay in (EARLY, MIDDLE, RECOVERY):
        assessment = row["checkpoints"][str(delay)]
        policy, value = assessment["policy"], assessment["value"]
        if (policy != ticket_at(row["learner"]["tickets"], row["switch"] + delay) or not 0 <= value <= 1
                or (policy is None and value != floor)):
            raise ValueError("the recovery checkpoint does not match the registered release")
        checkpoints[delay] = (policy, value)
    return checkpoints


def checkpoint_trace(row, floor):
    checkpoints = checkpoint_history(row, floor)
    edit, learner = row["switch"], row["learner"]
    upgrades = [cycle for cycle in learner["cycles"] if cycle.get("upgrade")]
    return dict(checkpoints=checkpoints,
                upgrades={delay for delay in checkpoints
                          if any(cycle["start"] <= edit + delay < cycle["finish"] for cycle in upgrades)},
                alarms=tuple(event["time"] - edit for event in learner["alarms"]))


def stage_flags(row, floor):
    learned = row["learner"]
    mode, edit, cutoff = row["regime"], row["switch"], row["cutoff"]
    stage = "initial" if mode == "stationary" else str(RECOVERY)
    checkpoint = row["checkpoints"][stage]
    initial_fit = row["mechanism"]["initial"] or {}
    initial = learned["initial"] is not None
    at_edit = ticket_at(learned["tickets"], edit - 1) is not None
    changes = [event for event in learned["alarms"] if edit < event["time"] <= cutoff and event["stage"] in ALARMS]
    first = min((event["time"] for event in changes), default=None)
    early = first is not None and first <= edit + EARLY
    repair = [cycle for cycle in learned["cycles"] if cycle.get("bank") and edit <= cycle["start"] <= cycle["finish"] <= cutoff]
    after_alarm = first is not None and any(first <= cycle["start"] for cycle in repair)
    repaired = {cycle["policy"] for cycle in repair if cycle["proof"]["bound"] > 0}
    renewed = {cycle["policy"] for cycle in learned["cycles"] if cycle.get("renewal") and cycle["proof"]["bound"] > 0
               and edit <= cycle["start"] <= cycle["finish"] <= cutoff}
    current = checkpoint["policy"]
    gain = (checkpoint["value"] - floor) / (1 - floor)
    if current is None and gain != 0:
        raise ValueError("retreat at the checkpoint had nonzero gain")
    return dict(discovered=initial_fit.get("goals", 0) > 0, initial=initial, at_edit=at_edit, early=early,
                repair=bool(repair), after_alarm=after_alarm, certified=bool(repaired), active=current is not None,
                repaired_active=current in repaired, renewed_active=current in renewed, gain=gain,
                **checkpoint_trace(row, floor))


def verified_cases(suite, family, source):
    protocol, draws = PANELS[suite]
    return verified_family(protocol, draws, family, source, stage_flags)


def verified_shard(path, seal):
    receipt = read_json(path.with_suffix(".json"))
    count = receipt.get("rows")
    if type(count) is not int or count <= 0 or receipt != dict(sha256=file_hash(path), lock=seal, rows=count):
        raise ValueError(f"unverified source shard {path.name}")

    def records():
        observed = 0
        for observed, row in enumerate(read_records(path), 1):
            yield row
        if observed != count:
            raise ValueError(f"source row count did not match the receipt for {path.name}")

    return receipt, records()


def verified_family(protocol, draws, family, source, summarize):
    seal = protocol.lock()
    spec = protocol.FAMILIES[family]
    if not spec.qualified:
        raise ValueError("stage frequencies require a qualifying family")
    groups = {mode: [] for mode in protocol.regimes(family)}
    expected = {(mode, draw) for mode in groups for draw in draws}
    seen = set()
    for path in sorted(source.rglob("*.jsonl.gz")):
        _, shard = verified_shard(path, seal)
        for row in shard:
            identity = row["regime"], row["draw"]
            learned = row["learner"]
            if (row["family"] != family or identity not in expected or identity in seen or learned["spent"] != TOTAL
                or learned["blocked"] or not CHANGE_WINDOW[0] <= row["switch"] <= CHANGE_WINDOW[1]
                or row["cutoff"] != row["switch"] + RECOVERY):
                raise ValueError(f"unexpected or invalid registered draw {identity}")
            seen.add(identity)
            groups[row["regime"]].append(summarize(row, spec.baseline))
    if seen != expected:
        raise ValueError("conditional stage assessment requires the complete registered family")
    return groups


def stage_counts(suite, family, groups):
    records, gains = [], []
    for mode, rows in groups.items():
        discovered = [row for row in rows if row["discovered"]]
        approved = [row for row in rows if row["initial"]]
        active_before = [row for row in rows if row["at_edit"]]
        early = [row for row in active_before if row["early"]]
        attempts = [row for row in rows if row["repair"]]
        proofs = [row for row in attempts if row["certified"]]
        active = [row for row in rows if row["active"]]
        tests = [("all draws", "discovered", rows), ("initial reward discovered", "initial", discovered),
                 ("all draws", "active", rows)]
        if mode == "stationary":
            tests.extend([("initial certificate", "at_edit", approved), ("active at the comparison time", "early", active_before)])
        else:
            tests.extend([("initial certificate", "at_edit", approved), ("active at the edit", "early", active_before),
                          ("early alarm while active", "after_alarm", early), ("repair attempted", "certified", attempts),
                          ("fresh repair proof", "repaired_active", proofs), ("active at recovery", "repaired_active", active),
                          ("active at recovery", "renewed_active", active)])
        for condition, event, examples in tests:
            n = len(examples)
            positives = sum(row[event] for row in examples)
            records.append(dict(panel=suite, family=family, regime=mode, condition=condition, event=event,
                                trials=n, successes=positives, proportion=positives / n if n else None))
        gains.append(dict(panel=suite, family=family, regime=mode, draws=len(rows), active=len(active),
                          ceiling_gain=mean(row["gain"] for row in rows),
                          ceiling_gain_given_active=mean(row["gain"] for row in active) if active else None))
    tail = .05 / (2 * len(records))
    for record in records:
        hits, total = record["successes"], record["trials"]
        record["simultaneous_lower"] = lower_event(hits, total, tail) if total else None
        record["simultaneous_upper"] = upper_binomial(hits, total, tail) if total else None
    return records, gains


def checkpoint_changes(suite, family, groups, floor):
    """Attribute paired gain changes to entering, leaving, or replacing a release."""
    tail = .05 / (2 * len(groups) * len(CHECKPOINT_PAIRS))
    width = 1 - floor
    for mode, rows in groups.items():
        for start, end in CHECKPOINT_PAIRS:
            contributions = {group: [] for group in ("inactive", "retained", "replaced", "withdrawn", "activated")}
            before, after, differences = [], [], []
            withdrawn_during_upgrade = withdrawn_without_alarm = 0
            for row in rows:
                old, old_value = row["checkpoints"][start]
                new, new_value = row["checkpoints"][end]
                delta = new_value - old_value
                if old == new:
                    if delta != 0:
                        raise ValueError("one policy had two values on the same scored reset stream")
                    group = "inactive" if old is None else "retained"
                elif old is None:
                    group = "activated"
                elif new is None:
                    group = "withdrawn"
                    if end in row["upgrades"]:
                        withdrawn_during_upgrade += 1
                        withdrawn_without_alarm += not any(start < alarm <= end for alarm in row["alarms"])
                else:
                    group = "replaced"
                contributions[group].append(delta)
                before.append(old_value)
                after.append(new_value)
                differences.append(delta)
            count = len(rows)
            lower = 2 * lower_mean([(1 + delta) / 2 for delta in differences], tail) - 1
            upper = 1 - 2 * lower_mean([(1 - delta) / 2 for delta in differences], tail)
            yield dict(panel=suite, family=family, regime=mode, start=start, end=end, draws=count,
                       ceiling_gain_start=(mean(before) - floor) / width, ceiling_gain_end=(mean(after) - floor) / width,
                       ceiling_gain_change=mean(differences) / width, simultaneous_lower=lower / width,
                       simultaneous_upper=upper / width, withdrawn_during_upgrade=withdrawn_during_upgrade,
                       withdrawn_during_upgrade_without_alarm=withdrawn_without_alarm,
                       **{group: len(part) for group, part in contributions.items()},
                       **{f"{group}_contribution": sum(contributions[group]) / (width * count)
                          for group in ("activated", "withdrawn", "replaced")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = verified_cases(args.panel, args.family, args.input)
    stages, gains = stage_counts(args.panel, args.family, rows)
    floor = PANELS[args.panel][0].FAMILIES[args.family].baseline
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "conditional-stages.csv", stages)
    write_csv(args.output / "availability-and-gain.csv", gains)
    write_csv(args.output / "checkpoint-changes.csv", list(checkpoint_changes(args.panel, args.family, rows, floor)))


if __name__ == "__main__":
    main()

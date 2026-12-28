"""Locate logged raw losses relative to the reset, first change, and last change."""

import argparse
from collections import Counter
from csv import DictReader
import json
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import reset_role_panel as design
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.localized_repair_transfer import changed_slots
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.predictable_roles import event_probability
from wide_transfer.reset_role_diagnostics import paired_sources
from wide_transfer.reset_role_schedule import ARMS, HIGH_PROBABILITY, add_roles


STAGES = ("by_reset", "before_first_change", "before_last_change", "after_last_change", "before_edit")


def classify(reset, commands, finish, edit):
    """Use the registered simulator's clock, evaluated before each command."""
    if not commands or not reset < commands[0] <= commands[-1] < finish:
        raise ValueError("a raw loss needs an ordered changed command before its outcome")
    for stage, time in zip(STAGES[:-1], (reset, commands[0], commands[-1], finish - 1), strict=True):
        if edit <= time:
            return stage
    return STAGES[-1]


def raw_assignments(row):
    cutoff = row["clocks"][-1]
    return [(time, p) for time, p in row["learned"]["roles"][ARMS[1]]["raw_losses"] if time <= cutoff]


def replay(row):
    family, regime, draw = row["family"], row["regime"], row["draw"]
    seed = f"{design.NAMESPACE}:{family}:{draw}"
    native = design.NativeEpisodes(family, regime, row["switch"], f"training:{seed}")
    reference = design.reference(native)
    observer = DeadlineController(reference)
    floor = design.enforced_floor(family, regime)
    entered = {}

    def score(trial):
        value = design.raw_return(native, trial)
        if value < floor:
            times = tuple(trial.start + 1 + slot for slot in changed_slots(observer, trial))
            entered[native.spent] = trial.start, times
        return value

    try:
        learned = add_roles(native, reference, seed, floor, score)
    finally:
        native.close()
    if json.loads(json.dumps(learned, sort_keys=True)) != row["learned"]:
        raise ValueError(f"the raw learner replay changed on {family}, {draw}")
    for finish, p in raw_assignments(row):
        start, commands = entered[finish]
        stage = classify(start, commands, finish, row["switch"])
        yield dict(family=family, draw=draw, finish=finish, reset=start, first_changed_command=commands[0],
                   last_changed_command=commands[-1], switch=row["switch"], assignment=p,
                   stage=stage)


def generate(source, output, family, part, parts):
    if not 0 <= part < parts or family not in design.FAMILIES or not design.FAMILIES[family].qualified:
        raise ValueError("provide a valid partition of the original visible cohort")
    matches = [pair["dynamics"] for (name, _), pair in sorted(paired_sources(source).items())
               if name == family and raw_assignments(pair["dynamics"])]
    rows = [item for row in matches[part::parts] for item in replay(row)]
    if not rows:
        raise ValueError("this partition contains no registered raw-loss events")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


def report(source, replays, output):
    matched = paired_sources(source)
    expected = {(family, draw, time): p for (family, draw), pair in matched.items() for time, p in raw_assignments(pair["dynamics"])}
    records = {}
    for path in sorted(replays.glob("*.csv")):
        with path.open() as stream:
            for row in DictReader(stream):
                key = row["family"], int(row["draw"]), int(row["finish"])
                if key in records or expected.get(key) != float(row["assignment"]) or row["stage"] not in STAGES:
                    raise ValueError(f"unverified timing replay {key}")
                records[key] = row
    if records.keys() != expected.keys():
        raise ValueError("the time replay needs every raw-loss event in the visible dynamics cohorts")
    results = []
    families = sorted({family for family, _ in matched})
    for family in families:
        stages, high = Counter(), Counter()
        actual, at_reset, at_first, at_last = [], [], [], []
        for draw in design.DRAWS:
            losses = [(p, records[family, draw, time]["stage"]) for time, p in raw_assignments(matched[family, draw]["dynamics"])]
            stages.update(stage for _, stage in losses)
            high.update(stage for p, stage in losses if p == HIGH_PROBABILITY)
            actual.append(event_probability(p for p, _ in losses))
            for index, scores in enumerate((at_reset, at_first, at_last)):
                scores.append(event_probability(LIVE_PROBABILITY if stage in STAGES[:index + 1] else p for p, stage in losses))
        results.append(dict(family=family, draws=len(actual), raw_events=sum(stages.values()),
                            **{f"raw_{stage}": stages[stage] for stage in STAGES},
                            **{f"high_{stage}": high[stage] for stage in STAGES},
                            actual_operational_harm=mean(actual), ideal_reset_harm=mean(at_reset),
                            ideal_first_change_harm=mean(at_first), ideal_last_change_harm=mean(at_last)))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    replay_parser = commands.add_parser("replay")
    replay_parser.add_argument("--output", type=Path, required=True)
    replay_parser.add_argument("--family", required=True)
    replay_parser.add_argument("--part", type=int, required=True)
    replay_parser.add_argument("--parts", type=int, required=True)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--replays", type=Path, required=True)
    report_parser.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    operation = args.pop("operation")
    (generate if operation == "replay" else report)(**args)

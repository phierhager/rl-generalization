"""Replay scope exits that coincide with the other arm's harmful command."""

import argparse
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import guarded_panel as design
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_diagnostics import groups
from wide_transfer.guarded_transfer import ARMS, run


def capture(family, row, arm, start, end):
    seed = f"{design.NAMESPACE}:{family}:{row['draw']}"
    law = row["regime"]
    native = design.NativeEpisodes(family, law, row["switch"], f"training:{seed}")
    original_reset, original_step = native.reset, native.step
    observations, actions = {}, {}

    def reset():
        time = native.spent
        observation = original_reset()
        if start <= time <= end:
            observations[time] = observation, native.read_before_action()
        return observation

    def step(action):
        time = native.spent
        record = start <= time <= end
        cue = native.read_before_action() if record else None
        executed, outcome = original_step(action)
        if record:
            actions[time] = (action, executed, cue, outcome, native.raw)
        return executed, outcome

    native.reset, native.step = reset, step
    try:
        reproduced = run(native, design.reference(native), seed, design.enforced_floor(family, law), arm,
                         lambda trial: design.raw_return(native, trial))
    finally:
        native.close()
    original = {key: value for key, value in row["arms"][arm].items() if key != "scores"}
    if json.loads(json.dumps(reproduced)) != original:
        raise ValueError(f"the original learning trace did not reproduce for {family}/{law}/{row['draw']}/{arm}")
    return observations, actions


def cases(rows, horizon):
    for row in sorted(rows, key=lambda sample: sample["draw"]):
        first, repeated = (row["arms"][arm] for arm in ARMS)
        if repeated["raw_losses"]:
            continue
        for start, end, remaining, prior_changes, harm in repeated["scope_exits"]:
            withheld = start + 1 + horizon - remaining
            if prior_changes and not harm and withheld + 1 in first["raw_losses"] and row["switch"] <= withheld:
                yield row, start, withheld, end, prior_changes
                break


def post_repair(rows):
    for row in sorted(rows, key=lambda sample: sample["draw"]):
        repeated = row["arms"][ARMS[1]]
        repair = repeated["repair"]
        if repair is not None and repair["approved"]:
            for time in repeated["raw_losses"]:
                if repair["finish"] < time <= row["clocks"][-1]:
                    yield row, repair, time
                    break


def tail_cause(family, row, repair, loss):
    horizon = design.FAMILIES[family].horizon
    resets, actions = capture(family, row, ARMS[1], loss - horizon - 1, loss)
    start = max(time for time in resets if time < loss)
    source = design.NativeEpisodes(family, row["regime"], 0, "reference-replay")
    try:
        reference = DeadlineController(design.reference(source))
    finally:
        source.close()
    context = reference.representation.start(resets[start][0])
    changes = []
    for age, time in enumerate(range(start + 1, loss - 1)):
        _, executed, _, outcome, _ = actions[time]
        command = reference.action(context, horizon - age)
        if command != executed:
            changes.append((age, executed))
        context = reference.representation.advance(context, executed, outcome.observation)
    _, executed, cue, outcome, reward = actions[loss - 1]
    command = reference.action(context, horizon - (loss - start - 2))
    if not outcome.done or reward >= design.FAMILIES[family].baseline:
        raise ValueError(f"the recorded repaired loss was absent for {family}/{row['draw']}")
    return dict(family=family, draw=row["draw"], recertified=repair["finish"], lost_at=loss,
                command=executed, follows_reference=command == executed, cue=cue,
                earlier_changes=json.dumps(changes), raw=reward)


def report(source, output, tail_output, limit):
    selected = groups(source)
    fields, tails = [], []
    for (family, law), rows in sorted(selected.items()):
        if law != "dynamics":
            continue
        horizon = design.FAMILIES[family].horizon
        for index, (row, start, blocked, end, earlier) in enumerate(cases(rows, horizon)):
            if index >= limit:
                break
            old, new = (capture(family, row, arm, start, end) for arm in ARMS)
            matches = (old[0].get(start) is not None and old[0].get(start) == new[0].get(start)
                       and all(old[1].get(t) is not None and old[1].get(t) == new[1].get(t) for t in range(start + 1, blocked)))
            if not matches or blocked not in old[1] or blocked not in new[1]:
                raise ValueError(f"the matched withdrawal history was absent for {family}/{row['draw']}")
            first, repeated = old[1][blocked], new[1][blocked]
            completion = new[1][end - 1]
            floor = design.FAMILIES[family].baseline
            if first[1] == repeated[1] or first[2] != repeated[2] or first[-1] >= floor or completion[-1] < floor:
                raise ValueError(f"the later action and retained prefix did not explain {family}/{row['draw']}")
            fields.append(dict(family=family, draw=row["draw"], edit=row["switch"], reset=start, withheld=blocked,
                               prior_changes=earlier, control_command=first[1], repeated_command=repeated[1],
                               changed_reading=first[2], control_raw=first[-1], repeated_raw=completion[-1]))
        for index, (row, repair, loss) in enumerate(post_repair(rows)):
            if index >= limit:
                break
            tails.append(tail_cause(family, row, repair, loss))
    if not fields:
        raise ValueError("no registered draws exhibited matched late withdrawal")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, fields)
    if tails:
        tail_output.parent.mkdir(parents=True, exist_ok=True)
        write_csv(tail_output, tails)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tail-output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=3, choices=range(1, 13))
    report(**vars(parser.parse_args()))

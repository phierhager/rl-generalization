"""Restore the omitted middle command on exact web-controller loss resets."""

import argparse
from copy import deepcopy
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import guarded_panel as design
from wide_transfer.compose_decisions_transfer import controller
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_diagnostics import groups
from wide_transfer.guarded_replay import post_repair
from wide_transfer.guarded_transfer import ARMS, run
from wide_transfer.guarded_web import CRUISE, DISTRIBUTE
from wide_transfer.transport_learner import CheckedTrials


def replay(row, repair, loss):
    family, law, draw = row["family"], row["regime"], row["draw"]
    seed = f"{design.NAMESPACE}:{family}:{draw}"
    physical = design.NativeEpisodes(family, law, row["switch"], f"training:{seed}")
    original_reset = physical.reset
    original = tuple((age, default, tuple(map(tuple, rules))) for age, default, rules in repair["candidate"])
    if tuple(command for _, command, _ in original) != (DISTRIBUTE, CRUISE, DISTRIBUTE):
        raise ValueError("the recorded rare-loss case used a different composition")
    if any(rules for _, _, rules in original):
        raise ValueError("the exact comparison needs the original fixed execution schedule")
    modified = (original[0], (original[1][0], DISTRIBUTE, ()), original[2])
    target = loss - original[-1][0] - 2
    outcomes = []

    def reset():
        if physical.spent == target:
            for plan in (original, modified):
                branch = design.NativeEpisodes(family, law, row["switch"], f"fixed:{seed}")
                branch.task = deepcopy(physical.task)
                branch.spent = target
                try:
                    b = DeadlineController(design.reference(branch))
                    cap = target + branch.interface.horizon + 1
                    trial = episode(CheckedTrials(branch), cap, controller(b, plan))
                    outcomes.append((branch.raw, len(trial.trace)))
                finally:
                    branch.close()
        return original_reset()

    physical.reset = reset
    try:
        learned = run(physical, design.reference(physical), seed, design.enforced_floor(family, law), ARMS[1],
                      lambda trial: design.raw_return(physical, trial))
    finally:
        physical.close()
    signed = {key: value for key, value in row["arms"][ARMS[1]].items() if key != "scores"}
    if json.loads(json.dumps(learned)) != signed or len(outcomes) != 2 or outcomes[0][0] >= design.FAMILIES[family].baseline:
        raise ValueError(f"the original rare-loss trajectory failed exact reproduction on draw {draw}")
    return dict(draw=draw, reset=target, raw_loss_time=loss, middle_age=original[1][0], original_middle=CRUISE,
                new_middle=DISTRIBUTE, original_raw=outcomes[0][0], new_raw=outcomes[1][0],
                original_commands=outcomes[0][1], new_commands=outcomes[1][1])


def report(source, output):
    rows = groups(source)["wound_web", "dynamics"]
    cases = [replay(row, repair, loss) for index, (row, repair, loss) in enumerate(post_repair(rows)) if index < 3]
    if len(cases) != 3:
        raise ValueError("the original panel did not supply the three planned tail replays")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))

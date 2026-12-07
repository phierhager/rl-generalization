"""Measure whether live alarms and repairs track changes in the incumbent's value."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from wide_transfer import certified_feedback_study, live_response_study
from wide_transfer.certified_marker_memory import restore as restore_feedback
from wide_transfer.continual_evaluation import EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.live_response_learner import restore as restore_live
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ticket_at


PANELS = {"bin_pack": live_response_study, "breakout": live_response_study, "space_invaders": certified_feedback_study,
          "fish_swim": live_response_study, "insert_peg": certified_feedback_study, "search_and_rescue": certified_feedback_study}
RESETS = 32
MATERIAL_DROP = 0.10


def returns(panel, family, mode, policy, seed):
    restore = restore_feedback if panel is certified_feedback_study else restore_live
    values = []
    for restart in range(RESETS):
        world = panel.PANEL.construct(family, mode, 0, f"{seed}:{restart}")
        try:
            if world.interface.features:
                expose_public(world)
            horizon = world.interface.horizon
            candidate = restore(policy, horizon)
            values.append(episode(world, horizon + 1, candidate).returned)
            if world.blocked:
                raise ValueError("the stale-policy assessment violated the registered action catalogue")
        finally:
            world.close()
    return values


def describe(panel, family, row, stationary_replays):
    mode, draw, switch, cutoff = row["regime"], row["draw"], row["switch"], row["cutoff"]
    learned = row["learner"]
    floor = panel.FAMILIES[family].baseline
    stale = ticket_at(learned["tickets"], switch - 1)
    released = row["checkpoints"][str(RECOVERY)]
    if stale is None:
        return dict(family=family, regime=mode, draw=draw, exposed=False, with_alarm=False, early_alarm=False,
                    tried_repair=False, assessed_recertification=False, recertified_live=False, material_drop=False,
                    stable=None, changed=None, drop=None, assessed_recovery=released["value"], restored_gain=None)
    seed = f"live-consequence:{panel.PANEL.namespace}:{family}:{draw}"
    old_record = learned["records"][stale]
    replay_key = draw, stale
    if replay_key not in stationary_replays:
        stationary_replays[replay_key] = returns(panel, family, "stationary", old_record, seed)
    stable = stationary_replays[replay_key]
    changed = stable if mode == "stationary" else returns(panel, family, mode, old_record, seed)
    drop = mean(a - b for a, b in zip(stable, changed, strict=True)) / (1 - floor)
    alarms = [event for event in learned["alarms"] if switch < event["time"] <= cutoff and event["stage"] != "audit"]
    first = min(alarms, key=lambda event: event["time"], default=None)
    repair = [cycle for cycle in learned["cycles"] if first is not None and cycle.get("bank")
              and first["time"] <= cycle["start"] <= cycle["finish"] <= cutoff]
    proved = [cycle for cycle in repair if cycle["proof"]["bound"] > 0]
    recovered_record = learned["records"].get(released["policy"])
    if released["policy"] == stale:
        recovered = mean(changed)
    else:
        recovered = mean(returns(panel, family, mode, recovered_record, seed)) if recovered_record is not None else floor
    return dict(family=family, regime=mode, draw=draw, exposed=True, with_alarm=first is not None,
                early_alarm=first is not None and first["time"] <= switch + EARLY, tried_repair=bool(repair),
                assessed_recertification=bool(proved),
                recertified_live=any(cycle["policy"] == released["policy"] for cycle in proved),
                material_drop=drop >= MATERIAL_DROP, stable=mean(stable), changed=mean(changed), drop=drop,
                assessed_recovery=recovered, restored_gain=(recovered - mean(changed)) / (1 - floor))


def report(family, directory, output):
    panel = PANELS[family]
    seal = panel.lock()
    modes = panel.regimes(family)
    expected = {(mode, draw) for mode in modes for draw in range(panel.DRAW_BASE, panel.DRAW_BASE + panel.DRAWS)}
    samples = {}
    stationary_replays = {}
    for path in sorted(directory.rglob("*.jsonl.gz")):
        source = list(read_records(path))
        if read_json(path.with_suffix(".json")) != dict(sha256=file_hash(path), lock=seal, rows=len(source)):
            raise ValueError(f"source receipt failed for {path.name}")
        for row in source:
            mode, draw = row["regime"], row["draw"]
            identity = mode, draw
            if (row["family"] != family or identity not in expected or identity in samples
                or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]):
                raise ValueError(f"unexpected source identity {identity}")
            samples[identity] = describe(panel, family, row, stationary_replays)
    if samples.keys() != expected:
        raise ValueError("episode consequences require the complete registered family")

    cells = []
    for mode in modes:
        cases = [r for (label, _), r in samples.items() if label == mode]
        exposed = [r for r in cases if r["exposed"]]
        material = [r for r in exposed if r["material_drop"]]
        medium = [r for r in exposed if not r["material_drop"]]
        alarmed = [r for r in exposed if r["early_alarm"]]
        silent = [r for r in exposed if not r["early_alarm"]]
        cells.append(dict(family=family, regime=mode, draws=len(cases), active=len(exposed), substantial_drop=len(material),
                          early_alarm_after_drop=sum(r["early_alarm"] for r in material),
                          other_early_alarm=sum(r["early_alarm"] for r in medium),
                          recertified_after_drop=sum(r["assessed_recertification"] for r in material),
                          active_recertification_after_drop=sum(r["recertified_live"] for r in material),
                          mean_active_loss=mean(r["drop"] for r in exposed) if exposed else None,
                          mean_alarmed_loss=mean(r["drop"] for r in alarmed) if alarmed else None,
                          mean_unalarmed_loss=mean(r["drop"] for r in silent) if silent else None,
                          mean_recovered_gain_after_drop=mean(r["restored_gain"] for r in material) if material else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", [samples[key] for key in sorted(samples)])
    write_csv(output / "consequences.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PANELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.family, args.input, args.output)

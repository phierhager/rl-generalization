"""Use repeatable public reset evidence to allocate operational roles."""

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from random import Random

from wide_transfer.localized_repair_transfer import ARMS as REPAIR_ARMS, run
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY, TOTAL


ARMS = ("constant_low", "reset_evidence", "constant_high")
HIGH_PROBABILITY = .95
HISTORY = 192
MIN_REPEAT = 128


@dataclass(frozen=True)
class Reading:
    start: int
    finish: int
    signal: int | None
    value: float


def trusted_signals(history, floor):
    """Retain repeated signatures without observed losses in the fixed audit slice."""
    if len(history) != HISTORY:
        raise ValueError("each release requires a complete, precommitted audit slice")
    count = Counter(reading.signal for reading in history if reading.signal is not None)
    failed = {reading.signal for reading in history if reading.value < floor}
    return tuple(sorted(signal for signal, n in count.items() if n >= MIN_REPEAT and signal not in failed))


def assignment(arm, signal, trusted):
    if arm == ARMS[0]:
        return LIVE_PROBABILITY
    if arm == ARMS[1]:
        return HIGH_PROBABILITY if signal in trusted else LIVE_PROBABILITY
    if arm == ARMS[2]:
        return HIGH_PROBABILITY
    raise ValueError("unknown operational schedule")


def add_roles(environment, reference, seed, floor, score):
    """Preserve one protected learner path and replay only the randomized role."""
    readings = []

    def log(trial):
        value = score(trial)
        signal = environment.reset_signal
        if signal is not None and type(signal) is not int:
            raise ValueError("the pre-action signal must be categorical or missing")
        readings.append(Reading(trial.start, environment.spent, signal, value))
        return value

    learned = run(environment, reference, seed, floor, REPAIR_ARMS[1], log)
    if learned["refused"]:
        return learned
    ends = [reading.finish for reading in readings]
    releases = []
    for time, plan in learned["timeline"]:
        if plan is None:
            continue
        end = bisect_right(ends, time)
        if end < HISTORY or ends[end - 1] != time:
            raise ValueError("operational updates must use completed audit evidence")
        releases.append(dict(time=time, trusted=trusted_signals(readings[end - HISTORY:end], floor)))

    operational_rng = {arm: Random(f"reset-role:{arm}:{seed}") for arm in ARMS}
    masks = {arm: dict(raw_losses=[], operational_losses=[], assignment_total=0., draws=0) for arm in ARMS}
    monitor = replay_monitor(readings, learned["timeline"], learned["repair"], releases)
    for reading, trusted in monitor:
        for arm, record in masks.items():
            probability = assignment(arm, reading.signal, trusted)
            live = operational_rng[arm].random() < probability
            record["draws"] += int(live)
            record["assignment_total"] += probability
            if reading.value < floor:
                record["raw_losses"].append((reading.finish, probability))
                if live:
                    record["operational_losses"].append(reading.finish)
    if (any([event["time"] for event in learned["alarms"] if event["cause"] == "raw_loss"]
            != [time for time, _ in mask["raw_losses"]] for mask in masks.values())
            or learned["spent"] > TOTAL):
        raise ValueError("the alternative roles changed the registered withdrawal events")
    return dict(learned, shadow_episodes=len(monitor), releases=releases, roles=masks)


def replay_monitor(readings, timeline, repair, releases):
    """Replay exposure only when a certified policy is monitored outside audits."""
    times = [time for time, _ in timeline]
    trusted = {release["time"]: release["trusted"] for release in releases}
    result = []
    for reading in readings:
        position = bisect_right(times, reading.start) - 1
        time, plan = timeline[position]
        if plan is None or (repair is not None and repair["start"] <= reading.start < repair["finish"]):
            continue
        result.append((reading, trusted[time]))
    return result


def status(learned, clock):
    start, plan = next((time, current) for time, current in reversed(learned["timeline"]) if time <= clock)
    if plan is None:
        return None, ()
    return plan, next(release["trusted"] for release in learned["releases"] if release["time"] == start)

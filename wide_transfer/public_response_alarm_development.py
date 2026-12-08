"""Replay public feedback under arbitrary edits and compare alarms on the same histories."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.experiment import identifier
from wide_transfer.core import episode
from wide_transfer.panel import REGIMES
from wide_transfer.public_feedback_windows_development import check, prepare
from wide_transfer.public_readout_development import PublicVector, assess, expose_public
from wide_transfer.public_response_policy import RecordedResponse
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.span_checked_feedback_development import WORLDS
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.verify_adaptive_structure import verify


DRAWS, SHARDS = range(1070050, 1070058), 4
ARMS = ("public_innovation", "decision_margin", "lower_payout")
CALIBRATION, BUDGET = 4096, 8192
SWITCH_WINDOW = (2049, 4095)
PREFIX, TIMELY = 4, 1024


def encode(feedback, observation, previous):
    current, delta = np.split(observation.public, 2)
    position = feedback.observe(current)
    if feedback.history:
        difference = position - feedback.observe(current - delta)
        if feedback.angles:
            wrapped = difference[-len(feedback.angles):]
            wrapped[...] = (wrapped + np.pi) % (2 * np.pi) - np.pi
        position = np.r_[position, difference, feedback.commands[feedback.indices.get(previous, -1)]]
    return ((position - feedback.centers) / feedback.scales) @ feedback.basis


def innovation(feedback, observation, previous, action, next_observation):
    initial = encode(feedback, observation, previous)
    actual = encode(feedback, next_observation, action)
    predicted = feedback.transition @ initial + feedback.bias + feedback.offset
    chosen = feedback.indices[action]
    error = actual - predicted[chosen]
    centered = predicted - feedback.goal
    costs = np.einsum("bi,ij,bj->b", centered, feedback.cost, centered) + feedback.effort
    gap = costs - costs[chosen]
    revision = 2 * ((predicted - predicted[chosen]) @ feedback.cost @ error)
    relative = np.abs(revision) / (np.abs(gap) + .05 * np.mean(np.abs(gap)) + 1e-8)
    scores = float(np.linalg.norm(error)), float(relative.max())
    if not np.isfinite(scores).all():
        raise ValueError("the response alarm received a nonfinite fitted innovation")
    return scores


def stream(family, law, seed, switch, policy, budget, fixed):
    source = expose_public(WORLDS[family](family, law, switch, seed))
    try:
        world = CheckedTrials(source)
        cap = world.interface.horizon + 1
        signals, pre_edit = [], []
        while world.spent + cap <= budget and (not fixed or len(signals) < budget // cap):
            trial = episode(world, budget, policy)
            signal = []
            observation, previous = trial.observation, -1
            for _, action, result in trial.trace[:PREFIX]:
                if action in policy.base.indices and isinstance(observation, PublicVector) and isinstance(result.observation, PublicVector):
                    signal.append(innovation(policy.base, observation, previous, action, result.observation))
                observation, previous = result.observation, action
            mass, relevant = np.max(signal, axis=0) if signal else (0., 0.)
            prefix_time = trial.start + 1 + min(len(trial.trace), PREFIX)
            scores = (float(mass), float(relevant), 1 - trial.returned)
            signals.append(((prefix_time, prefix_time, world.spent), scores))
            if world.spent <= switch:
                pre_edit.append((trial.start, world.spent, int(trial.observation),
                                 [(action, int(result.observation), result.reward) for _, action, result in trial.trace]))
            if trial.returned < world.interface.fixed_retreat:
                raise ValueError("a monitored development episode left its protected payout floor")
        if source.blocked:
            raise ValueError("a monitored development episode used an unavailable command")
        return signals, identifier(pre_edit)
    finally:
        source.close()


def case(family, draw):
    seed = f"public-response-alarm:{family}:{draw}"
    make = WORLDS[family]
    _, bank, cost = prepare(make, family, "stationary", seed)
    measured = {name: check(make, family, "stationary", seed, policy, cost)[:2] + (forecast,)
                for name, (policy, supported, forecast) in bank.items() if supported}
    chosen = min(measured, key=measured.get, default=None)
    candidate = RecordedResponse.restore(RecordedResponse.capture(bank[chosen][0].base).record()) if chosen else None
    baseline = assess(make, family, "stationary", f"gain:{seed}", candidate)[:3] if candidate else (None, None, False)
    switch = Random(f"change:{seed}").randint(*SWITCH_WINDOW)
    calibration = stream(family, "stationary", f"calibration:{seed}", 0, candidate, CALIBRATION, True)[0] if candidate else []
    pre_edit = None
    for law in REGIMES:
        assessed, digest = stream(family, law, f"monitor:{seed}", switch, candidate, BUDGET, False) if candidate else ([], "")
        if pre_edit is None:
            pre_edit = digest
        if pre_edit != digest:
            raise ValueError("a matched monitor observed different evidence before the edit")
        for index, arm in enumerate(ARMS):
            alarm = None
            if len(calibration) >= 12:
                rank = SequentialRanks(f"ranks:{seed}", [scores[index] for _, scores in calibration])
                for times, scores in assessed:
                    if rank.observe(scores[index]) >= 20:
                        alarm = times[index]
                        break
            valid = alarm is not None and law != "stationary" and alarm > switch
            yield dict(family=family, regime=law, draw=draw, arm=arm, candidate=chosen, h=PREFIX, prefix=digest,
                       value=baseline[0], assessment_certificate=baseline[2], calibration=len(calibration),
                       monitored=len(assessed), edit=switch, alarm=alarm, false_alarm=alarm is not None and not valid,
                       timely=bool(valid and alarm - switch <= TIMELY), delay=alarm - switch if valid else None,
                       mean_score=mean(row[index] for _, row in assessed) if assessed else None)


def study(family, shard, output):
    verify()
    if not 0 <= shard < SHARDS:
        raise ValueError("out-of-range feedback alarm shard")
    results = [row for draw in DRAWS[shard::SHARDS] for row in case(family, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", required=True, choices=WORLDS)
    parser.add_argument("--shard", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))

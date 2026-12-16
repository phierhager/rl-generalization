"""Test fixed certificate-time forecasts on three further decision families."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv, write_json
from wide_transfer import transport_response_panel as design
from wide_transfer.adaptive_bank_headroom import bank_keys
from wide_transfer.centered_switch_development import ASSESSMENT_RESETS, CHECKPOINTS, Evidence, FIT
from wide_transfer.certificate_time_forecast import SCORES, expected_crossing, growth_rates
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.core import episode
from wide_transfer.decision_switch_audit import changed_decision
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.public_readout_development import expose_public
from wide_transfer.public_response_learner import restore
from wide_transfer.transport_learner import CheckedTrials


STRIDE, OFFSET, RANK = 16, 6, 8
MIN_RECALL = .70


def shards(family):
    return [part for part in range(design.SHARDS[family])
            if any(draw % STRIDE == OFFSET for draw in DRAWS[part::design.SHARDS[family]])]


def assess(family, law, seed, record, count):
    native = expose_public(design.NativeEpisodes(family, law, 0, seed))
    try:
        world = CheckedTrials(native)
        cap = world.interface.horizon + 1
        policy = restore(record, world.interface)
        rewards = [episode(world, world.spent + cap, policy).returned for _ in range(count)]
        if native.blocked or min(rewards) < world.interface.fixed_retreat:
            raise ValueError("an archived controller exceeded its protected catalogue or payoff floor")
        return mean(rewards), world.spent
    finally:
        native.close()


def transcript(family, law, seed, pair, cap):
    native = expose_public(design.NativeEpisodes(family, law, 0, seed))
    try:
        world = CheckedTrials(native)
        floor = world.interface.fixed_retreat
        rng = Random(f"branch:{seed}")
        while world.spent + world.interface.horizon + 1 <= cap:
            chosen = rng.getrandbits(1)
            selected, alternate = (restore(pair[index], world.interface) for index in (chosen, 1 - chosen))
            trace = episode(world, cap, selected)
            if native.blocked or trace.returned < floor:
                raise ValueError("an independent contrast exceeded its protected limits")
            yield world.spent, changed_decision(trace, alternate), chosen, (trace.returned - floor) / (1. - floor)
    finally:
        native.close()


def forecast(pilot):
    training = [value for tick, differed, _, value in pilot if tick <= FIT // 2 and differed]
    centered = mean(training) if training else .5
    validation = [row for row in pilot if row[0] > FIT // 2]
    used = validation[-1][0] - validation[0][0] if len(validation) > 1 else 0
    credit = [(1 if branch else -1) * (value - centered) for _, differs, branch, value in validation[1:] if differs]
    projections = {score: expected_crossing(rate) for score, rate in growth_rates(credit, used).items()}
    return centered, used, len(credit), projections


def confirmed(test, centered):
    initial, contrast = Evidence(absolute=True), Evidence()
    for tick, differs, branch, value in test:
        if branch == 0:
            initial.add(value, tick)
        if differs:
            contrast.add((1 if branch else -1) * (value - centered), tick)
    return initial.time, contrast.time


def compare(row):
    family, law, draw = (row[field] for field in ("family", "regime", "draw"))
    floor = design.FAMILIES[family].baseline
    seed = f"transport-certificate-forecast:{family}:{law}:{draw}"
    learner = row["learner"]
    keys = bank_keys(learner["cycles"][:1])
    bank = [learner["records"][key] for key in keys]
    rank = [assess(family, law, f"rank:{seed}", record, RANK) for record in bank]
    ordered = sorted(range(len(bank)), key=lambda index: (-rank[index][0], index))[:2]
    if (draw // STRIDE) % 2:
        ordered.reverse()
    pair = tuple(bank[index] for index in ordered) if len(ordered) == 2 else ()
    pilot, test, scored = [], [], [(floor, 0)] * 2
    if len(pair) == 2:
        pilot = list(transcript(family, law, f"pilot:{seed}", pair, FIT))
        test = list(transcript(family, law, f"audit:{seed}", pair, CHECKPOINTS[-1]))
        scored = [assess(family, law, f"assess:{seed}", record, ASSESSMENT_RESETS) for record in pair]
    centered, timed, disagreements, predictions = forecast(pilot)
    initial, relative = confirmed(test, centered)
    difference = scored[1][0] - scored[0][0]
    for budget in CHECKPOINTS:
        passed = relative is not None and relative <= budget
        switch = passed and initial is not None and initial <= budget
        for score in SCORES:
            predicted = predictions[score]
            forecast_pass = predicted is not None and predicted <= budget
            yield dict(family=family, regime=law, draw=draw, score=score, budget=budget, offered=len(bank), pair=bool(pair),
                       forecast_time=predicted, proof_time=relative, actual=passed, predicted=forecast_pass,
                       correct_release=forecast_pass and passed, false_release=forecast_pass and not passed,
                       missed_release=passed and not forecast_pass,
                       capped_error=abs(min(predicted or budget + 1, budget + 1) - min(relative or budget + 1, budget + 1)),
                       actual_switch=switch, assessment_difference=difference, center=centered,
                       pilot_timed=timed, pilot_disagreements=disagreements, ranking_cost=sum(item[1] for item in rank),
                       pilot_cost=pilot[-1][0] if pilot else 0, confirmation_cost=test[-1][0] if test else 0,
                       assessment_cost=sum(item[1] for item in scored))


def study(family, source, output):
    seal = design.lock()
    draws = {draw for draw in DRAWS if draw % STRIDE == OFFSET}
    expected = {(law, draw) for law in design.regimes(family) for draw in draws}
    seen, rows = set(), []
    for shard in shards(family):
        path, = source.rglob(f"{family}-{shard}.jsonl.gz")
        assigned = set(DRAWS[shard::design.SHARDS[family]])
        _, records = verified_shard(path, seal)
        for row in records:
            identity = row["regime"], row["draw"]
            if row["draw"] not in draws:
                continue
            if (row["family"] != family or identity in seen or identity not in expected or row["draw"] not in assigned
                    or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]):
                raise ValueError("an archived forecast draw has an invalid registered identity")
            seen.add(identity)
            rows.extend(compare(row))
    if seen != expected:
        raise ValueError("the forecast experiment requires the complete selected source")
    cells = []
    for law in design.regimes(family):
        for score in SCORES:
            for budget in CHECKPOINTS:
                group = [row for row in rows if (row["regime"], row["score"], row["budget"]) == (law, score, budget)]
                switch_gains = [row["assessment_difference"] for row in group if row["actual_switch"]]
                cells.append(dict(family=family, regime=law, score=score, budget=budget, draws=len(group),
                                  switch_gain=mean(switch_gains) if switch_gains else None,
                                  assessed_decreases=sum(gain < 0 for gain in switch_gains),
                                  **{field: sum(row[field] for row in group) for field in ("pair", "actual", "predicted",
                                     "correct_release", "false_release", "missed_release", "actual_switch")},
                                  **{field: mean(row[field] for row in group) for field in ("capped_error",
                                     "assessment_difference", "ranking_cost", "pilot_cost", "confirmation_cost", "assessment_cost")}))
    selection = {score: [row for row in rows if row["score"] == score and row["budget"] == CHECKPOINTS[-1]]
                 for score in ("trigger_rate", "quadratic_growth")}
    baseline, model = selection["trigger_rate"], selection["quadratic_growth"]
    actual = sum(r["actual"] for r in model)
    correct = sum(r["correct_release"] for r in model)
    passed = bool(actual and correct / actual >= MIN_RECALL and sum(r["false_release"] for r in model)
                  < sum(r["false_release"] for r in baseline) and mean(r["capped_error"] for r in model)
                  < mean(r["capped_error"] for r in baseline))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "cells.csv", cells)
    write_json(output / "verdict.json", dict(family=family, qualified=passed, actual=actual, correct=correct))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    design_job = commands.add_parser("shards")
    design_job.add_argument("--family", choices=design.WITNESSES, required=True)
    worker = commands.add_parser("study")
    worker.add_argument("--family", choices=design.WITNESSES, required=True)
    worker.add_argument("--source", type=Path, required=True)
    worker.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "shards":
        print(" ".join(map(str, shards(args.family))))
    else:
        study(args.family, args.source, args.output)

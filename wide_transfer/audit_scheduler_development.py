"""Test whether predicting a certificate deadline improves how audit time is spent."""

import argparse
from contextlib import closing
from dataclasses import dataclass
from math import ceil, comb
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv, write_json
from wide_transfer import transport_response_panel as design
from wide_transfer.adaptive_bank_headroom import bank_keys
from wide_transfer.centered_switch_development import Evidence
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.transport_certificate_forecast import ASSESSMENT_RESETS, CHECKPOINTS, FIT, RANK, assess, forecast, transcript


STRIDE, OFFSET = 16, 13
ARMS = ("round_robin", "trigger_rate", "quadratic_growth")
CAP, RESERVE, QUANTUM = CHECKPOINTS[-1], 1024, 256
OPTIONS, GAIN, ERROR = 2, .015, .05


def shards(family):
    return [part for part in range(design.SHARDS[family])
            if any(draw % STRIDE == OFFSET for draw in DRAWS[part::design.SHARDS[family]])]


@dataclass(frozen=True)
class Probe:
    centered: float
    forecasts: dict
    transcript: list
    cost: int


class Queue:
    def __init__(self, pilot, limit):
        self.transcript = iter(pilot.transcript)
        self.centered = pilot.centered
        self.limit = limit
        self.evidence = Evidence()
        self.spent = 0
        self.available = True

    def add(self, time):
        result = next(self.transcript, None)
        if result is None:
            self.available = False
            return 0
        local, differs, branch, value = result
        cost = local - self.spent
        self.spent = local
        if differs:
            self.evidence.add((1 if branch else -1) * (value - self.centered), time + cost)
        return cost

    def permits(self, worst_case_cost):
        return self.available and self.spent + worst_case_cost <= self.limit


def schedule(mode, pilots, step, end=CAP):
    if mode == "round_robin":
        work = {index: Queue(probe, end) for index, probe in enumerate(pilots)}
        order = list(work)
    else:
        estimated = {index: probe.forecasts[mode] for index, probe in enumerate(pilots)
                     if probe.forecasts[mode] is not None and probe.forecasts[mode] <= end}
        order = sorted(estimated, key=lambda index: (estimated[index], index))
        work = {index: Queue(pilots[index], min(end, ceil(1.5 * estimated[index] / QUANTUM) * QUANTUM))
                for index in order}
    elapsed = 0
    while order and elapsed + step <= end:
        if mode == "round_robin":
            order.sort(key=lambda index: (work[index].spent, index))
        index = order[0]
        queue = work[index]
        if not queue.permits(step):
            order.pop(0)
            continue
        elapsed += queue.add(elapsed)
        if queue.evidence.time is not None:
            return index, elapsed
    return None, elapsed


def ready(family, law, seed, incumbent):
    bound, spent = Evidence(absolute=True), 0
    with closing(transcript(family, law, f"absolute:{seed}", (incumbent, incumbent), RESERVE)) as stream:
        for spent, _, _, value in stream:
            bound.add(value, spent)
            if bound.time is not None:
                break
    return bound.time, spent


def compare(row):
    family, law, draw = (row[field] for field in ("family", "regime", "draw"))
    floor, cap = design.FAMILIES[family].baseline, design.FAMILIES[family].horizon + 1
    seed = f"forecast-audit-schedule:{family}:{law}:{draw}"
    learner = row["learner"]
    cycle = learner["cycles"][:1]
    proposed = bank_keys(cycle)
    incumbent_key = cycle[0].get("policy") if cycle else None
    pilots, ranked, absolute, absolute_cost = [], [], None, 0
    base_value, assessment_cost = floor, 0
    shortlist_values = []
    if incumbent_key is not None:
        incumbent = learner["records"][incumbent_key]
        offered = [learner["records"][key] for key in proposed if key != incumbent_key]
        ranked = [assess(family, law, f"rank:{seed}", record, RANK) for record in offered]
        shortlist = sorted(range(len(offered)), key=lambda index: (-ranked[index][0], index))[:OPTIONS]
        absolute, absolute_cost = ready(family, law, seed, incumbent)
        base_value, assessment_cost = assess(family, law, f"score:{seed}", incumbent, ASSESSMENT_RESETS)
        for index in shortlist:
            pair = incumbent, offered[index]
            training = list(transcript(family, law, f"pilot:{seed}:{index}", pair, FIT))
            center, _, _, forecasts = forecast(training)
            validation = list(transcript(family, law, f"confirm:{seed}:{index}", pair, CAP)) if absolute is not None else []
            pilots.append(Probe(center, forecasts, validation, training[-1][0] if training else 0))
            value, cost = assess(family, law, f"score:{seed}", pair[1], ASSESSMENT_RESETS)
            shortlist_values.append(value)
            assessment_cost += cost
    clock = Random(f"recovery-clock:{seed}").randrange(1, CAP + 1)
    start = base_value if absolute is not None else floor
    for arm in ARMS:
        index, spent = schedule(arm, pilots, cap) if absolute is not None else (None, 0)
        cutoff_value = shortlist_values[index] if index is not None else start
        switch = spent if index is not None else None
        clock_value = cutoff_value if switch is not None and switch <= clock else start
        avg_value = start + (cutoff_value - start) * (CAP - spent) / CAP if switch is not None else start
        yield dict(family=family, regime=law, draw=draw, arm=arm, offered=len(proposed), shortlisted=len(pilots),
                   incumbent_proof=absolute, absolute_cost=absolute_cost, clock=clock, switch=switch,
                   ranking_cost=sum(cost for _, cost in ranked), pilot_cost=sum(item.cost for item in pilots),
                   proof_cost=spent, assessment_cost=assessment_cost, incumbent_value=start,
                   shortlist_best=max([base_value, *shortlist_values]), window_value=avg_value, clock_value=clock_value,
                   final_value=cutoff_value, observed_decrease=index is not None and cutoff_value < base_value,
                   nominal_duty=(CAP - spent) / CAP if switch is not None else 0.)


def study(family, source, output):
    seal = design.lock()
    draws = sorted(draw for draw in DRAWS if draw % STRIDE == OFFSET)
    laws = design.regimes(family)
    expected = {(law, draw) for law in laws for draw in draws}
    seen, rows = set(), []
    for part in shards(family):
        path, = source.rglob(f"{family}-{part}.jsonl.gz")
        assigned = set(DRAWS[part::design.SHARDS[family]])
        _, records = verified_shard(path, seal)
        for row in records:
            if row["draw"] not in draws:
                continue
            key = row["regime"], row["draw"]
            if (row["family"] != family or key in seen or key not in expected or row["draw"] not in assigned
                    or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]):
                raise ValueError("a scheduler record violated its sealed draw identity")
            seen.add(key)
            rows.extend(compare(row))
    if seen != expected:
        raise ValueError("the scheduler report requires every selected archived draw")
    indexed = {(row["regime"], row["draw"], row["arm"]): row for row in rows}
    values = ("ranking_cost", "pilot_cost", "absolute_cost", "proof_cost", "assessment_cost", "incumbent_value",
              "shortlist_best", "window_value", "clock_value", "final_value", "nominal_duty")
    cells, paired = [], []
    for law in laws:
        for arm in ARMS:
            block = [indexed[law, draw, arm] for draw in draws]
            cells.append(dict(family=family, regime=law, arm=arm, draws=len(block),
                              eligible=sum(row["incumbent_proof"] is not None for row in block),
                              switches=sum(row["switch"] is not None for row in block),
                              early_switches=sum(row["switch"] is not None and row["switch"] <= row["clock"] for row in block),
                              assessed_decreases=sum(row["observed_decrease"] for row in block),
                              **{key: mean(row[key] for row in block) for key in values}))
    for control in ARMS[:2]:
        deltas = [mean(indexed[law, draw, "quadratic_growth"]["window_value"] - indexed[law, draw, control]["window_value"]
                       for law in laws) for draw in draws]
        wins, losses = (sum(sign * delta > 1e-12 for delta in deltas) for sign in (1, -1))
        decided = wins + losses
        p = sum(comb(decided, positives) for positives in range(wins, decided + 1)) / 2 ** decided
        lift = mean(deltas)
        paired.append(dict(family=family, control=control, draws=len(deltas), wins=wins, losses=losses,
                           p=p, lift=lift, passed=lift >= GAIN and p <= ERROR / (2 * len(design.WITNESSES))))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired.csv", paired)
    write_json(output / "verdict.json", dict(family=family, qualified=all(row["passed"] for row in paired)))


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

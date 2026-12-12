"""Measure what the sealed candidate banks could achieve with hindsight selection."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import file_hash, read_json, write_csv
from online_study.__main__ import read_records
from wide_transfer import archived_study, inventory_study, replanning_study, resource_study
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import REGIMES
from wide_transfer.replanning_fit import restore
from wide_transfer.transport_learner import CheckedTrials


PANELS = {"boxoban": archived_study, "inventory_lost_sales": inventory_study, "job_shop": resource_study,
          "continuous_lander": replanning_study, "hungarian_rings": replanning_study}
OFFSETS = (3, 11, 19, 27)
STRIDE = 32
RESETS = 16


def sealed_draws(family, directory, offsets=OFFSETS):
    module = PANELS[family]
    seal = module.lock()
    draws = {draw for draw in range(module.DRAW_BASE, module.DRAW_BASE + module.DRAWS)
             if (draw - module.DRAW_BASE) % STRIDE in offsets}
    expected = {(mode, draw) for mode in REGIMES for draw in draws}
    seen = set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        rows = list(read_records(path))
        metadata = dict(sha256=file_hash(path), lock=seal, rows=len(rows))
        if read_json(path.with_suffix(".json")) != metadata:
            raise ValueError(f"sealed candidate bank did not verify: {path.name}")
        for row in rows:
            identity = row["regime"], row["draw"]
            if identity not in expected or identity in seen or row["family"] != family:
                raise ValueError(f"unexpected candidate bank: {row['family']}/{identity}")
            if row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]:
                raise ValueError(f"candidate bank violated its registered interaction budget: {identity}")
            seen.add(identity)
            yield row
    if seen != expected:
        raise ValueError(f"candidate bank replay is missing {len(expected - seen)} registered draws")


def review(family, row):
    panel = PANELS[family].PANEL
    learned = row["learner"]
    regime, draw = row["regime"], row["draw"]
    floor, horizon = panel.families[family].baseline, panel.families[family].horizon
    stationary = regime == "stationary"
    start = 0 if stationary else row["switch"]
    cutoff = BUDGET.initial if stationary else row["cutoff"]
    stage = row["checkpoints"]["initial" if stationary else str(RECOVERY)]
    finished = [cycle for cycle in learned["cycles"] if cycle.get("bank") and cycle["finish"] <= cutoff]
    fresh = [cycle for cycle in finished if start <= cycle["start"]]
    first = fresh[0] if fresh else None
    first_bank = {None, *first["bank"].values()} if first else {None}
    all_new = {None, *(key for cycle in fresh for key in cycle["bank"].values())}
    already_offered = {None, stage["policy"], *(key for cycle in finished for key in cycle["bank"].values())}
    selected = first["bank"][first["selected"]] if first else None
    measurements = {None: np.full(RESETS, floor)}
    starts = {}
    for key in sorted(already_offered - {None}):
        policy = restore(learned["records"][key], horizon)
        values = []
        for reset in range(RESETS):
            source = panel.construct(family, regime, 0, f"bank-headroom-{reset}:{panel.namespace}:{family}:{draw}")
            try:
                trial = episode(CheckedTrials(source), horizon + 1, policy)
                token = int(trial.observation)
                if token != starts.setdefault(reset, token):
                    raise ValueError("candidate evaluations did not share their public reset observations")
                if source.blocked or source.spent > horizon + 1:
                    raise ValueError("candidate evaluation violated the registered action interface")
                values.append(trial.returned)
            finally:
                source.close()
        measurements[key] = np.asarray(values)

    def opportunistic(keys):
        return float(np.stack([measurements[key] for key in keys]).max(axis=0).mean())

    def fixed(keys):
        divisor = RESETS // 2
        ranked = max(sorted(keys, key=lambda value: value or ""), key=lambda key: measurements[key][:divisor].mean())
        return float(measurements[ranked][divisor:].mean())

    return dict(family=family, regime=regime, draw=draw, score_resets=RESETS, live=stage["policy"] is not None,
                first_bank=len(first_bank) - 1, fresh_bank=len(all_new) - 1, total_bank=len(already_offered) - 1,
                selected=float(measurements[selected].mean()), released=float(measurements[stage["policy"]].mean()),
                first_fixed=fixed(first_bank), fresh_fixed=fixed(all_new), all_fixed=fixed(already_offered),
                first_hindsight=opportunistic(first_bank), fresh_hindsight=opportunistic(all_new),
                all_hindsight=opportunistic(already_offered), floor=floor)


def report(family, directory, output):
    rows = [review(family, row) for row in sealed_draws(family, directory)]
    rows.sort(key=lambda row: (REGIMES.index(row["regime"]), row["draw"]))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for mode in REGIMES:
        group = [row for row in rows if row["regime"] == mode]
        cells.append(dict(family=family, regime=mode, draws=len(group), live=sum(row["live"] for row in group),
                          **{field: mean(row[field] for row in group) for field in
                             ("first_bank", "fresh_bank", "total_bank", "selected", "released", "first_fixed", "fresh_fixed",
                              "all_fixed", "first_hindsight", "fresh_hindsight", "all_hindsight", "floor")}))
    write_csv(output / "bank-headroom.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PANELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.family, args.input, args.output)

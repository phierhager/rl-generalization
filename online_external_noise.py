"""Measure exploratory certificates under an intermediate native slip rate."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, write_csv, write_json
from online_external_lake import Spec, score
from online_external_policy import freeze
from online_study.__main__ import compressed_records, read_records


ENGINEERING_SEEDS = range(481000, 481012)


def engineering(output):
    output.mkdir(parents=True, exist_ok=True)
    settings = list(product((4, 8), (0.65, 0.85), ENGINEERING_SEEDS))
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for size, chance, seed in settings:
            spec = Spec(size, True, seed, generated=True, success_rate=chance)
            write(dict(spec=asdict(spec), **freeze(spec)))
    write_json(output / "freeze.json", dict(cases=len(settings), hashes={path.name: file_hash(path)}))
    rows = []
    for item in read_records(path):
        spec = Spec(**item["spec"])
        arms = item["arms"]
        for row in score(spec, arms):
            screen = arms[row["method"]]["screen_steps"]
            if row["fit_steps"] + screen + row["audit_steps"] > 4096 or row["blocked"]:
                raise ValueError("a frozen controller exceeds its interaction budget or action envelope")
            rows.append(dict(row, success_rate=spec.success_rate, screen_steps=screen))
    write_csv(output / "observations.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["success_rate"], row["method"]].append(row)
    curves = [dict(size=size, success_rate=chance, method=method, approvals=sum(r["approved"] for r in group),
                   **{field: mean(r[field] for r in group) for field in ("oracle", "selected_value", "certified")})
              for (size, chance, method), group in groups.items()]
    write_csv(output / "curves.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    engineering(parser.parse_args().output_dir)

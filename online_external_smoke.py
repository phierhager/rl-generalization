"""Exercise the external simulator interface on its published example maps."""

import argparse
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import file_hash, write_csv, write_json
from online_external_lake import GYMNASIUM_VERSION, Spec, freeze, score
from online_study.__main__ import compressed_records, read_records


ENGINEERING_SEEDS = range(411000, 411004)


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    settings = list(product((4, 8), (False, True), ENGINEERING_SEEDS))
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for size, slippery, seed in settings:
            spec = Spec(size, slippery, seed, generated=False)
            write(dict(spec=asdict(spec), arms=freeze(spec)))
    write_json(output / "freeze.json", dict(gymnasium=GYMNASIUM_VERSION, cases=len(settings),
                                            hashes={path.name: file_hash(path)}))
    rows = []
    for item in read_records(path):
        current = score(Spec(**item["spec"]), item["arms"])
        if any(row["blocked"] or row["selected_value"] > row["oracle"] + 1e-10 for row in current):
            raise ValueError("a frozen controller exceeds its external action envelope or oracle")
        rows.extend(current)
    write_csv(output / "observations.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["slippery"], row["method"]].append(row)
    curves = []
    lines = ["# External simulator engineering run", "",
             "| Map size | Slippery | Method | Oracle | Selected return | Certified gain | Approvals |",
             "| ---: | --- | --- | ---: | ---: | ---: | ---: |"]
    for (size, slippery, method), group in sorted(groups.items()):
        curve = dict(size=size, slippery=slippery, method=method, approvals=sum(r["approved"] for r in group),
                     **{field: mean(r[field] for r in group) for field in ("oracle", "selected_value", "certified")})
        curves.append(curve)
        lines.append(f"| {size} | {slippery} | {method} | {curve['oracle']:.3f} | {curve['selected_value']:.3f} | "
                     f"{curve['certified']:.3f} | {curve['approvals']} |")
    write_csv(output / "curves.csv", curves)
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    run(parser.parse_args().output_dir)

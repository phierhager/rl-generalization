"""Reassemble original qualification shards from smaller unchanged draw jobs."""

import argparse
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records
from wide_transfer import adaptive_novel_panel as design
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import RECOVERY, TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.verify import ROOT


REQUEST = ROOT / "wide_transfer" / "adaptive-novel-recovery-request.json"


def draws_for(family, shard):
    if family not in design.SHARDS or not 0 <= shard < design.SHARDS[family]:
        raise ValueError("the recovery job must be an original registered qualification shard")
    return DRAWS[shard::design.SHARDS[family]]


def request():
    intended = read_json(REQUEST)
    if intended["lock"] != design.lock() or intended["source_run"] != 47972329648:
        raise ValueError("the shard recovery request changed the protected qualification source")
    tasks = [(item["family"], item["shard"]) for item in intended["shards"]]
    if not tasks or len(tasks) != len(set(tasks)):
        raise ValueError("the recovery request contains no original shards or duplicates")
    for family, shard in tasks:
        draws_for(family, shard)
    return tasks


def matrix():
    return dict(include=[dict(family=family, shard=shard, draw=draw) for family, shard in request()
                         for draw in draws_for(family, shard)])


def validate(row, family, regime, draw):
    identity = (row["family"], row["regime"], row["draw"])
    if (identity != (family, regime, draw) or row["learner"]["spent"] != TOTAL or row["learner"]["blocked"]
            or row["cutoff"] != row["switch"] + RECOVERY):
        raise ValueError("a recovered draw changed its original qualification identity")


def part(family, shard, draw, output):
    seal = design.lock()
    if (family, shard) not in request() or draw not in draws_for(family, shard):
        raise ValueError("the repair job contains an unregistered trial")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}-{draw}.jsonl.gz"
    with compressed_records(path) as write:
        for law in design.regimes(family):
            row = design.PANEL.case(family, law, draw)
            validate(row, family, law, draw)
            write(row)
    write_json(path.with_suffix(".json"), dict(lock=seal, rows=len(design.regimes(family)), sha256=file_hash(path)))


def assemble(family, shard, directory, output):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    laws = design.regimes(family)
    draws = draws_for(family, shard)
    with compressed_records(path) as write:
        for draw in draws:
            candidate, = directory.rglob(f"{family}-{shard}-{draw}.jsonl.gz")
            receipt, records = verified_shard(candidate, seal)
            rows = list(records)
            if len(rows) != len(laws) or receipt["rows"] != len(laws):
                raise ValueError("the original qualification draw must cover every registered regime")
            for law, row in zip(laws, rows, strict=True):
                validate(row, family, law, draw)
                write(row)
    write_json(path.with_suffix(".json"), dict(lock=seal, rows=len(laws) * len(draws), sha256=file_hash(path)))


def join(directory, output):
    for family, shard in request():
        assemble(family, shard, directory, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    worker = commands.add_parser("part")
    worker.add_argument("--family", required=True)
    worker.add_argument("--shard", type=int, required=True)
    worker.add_argument("--draw", type=int, required=True)
    worker.add_argument("--output", type=Path, required=True)
    assembly = commands.add_parser("assemble")
    assembly.add_argument("--input", type=Path, dest="directory", required=True)
    assembly.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args())
    operation = options.pop("command")
    if operation == "matrix":
        print(json.dumps(matrix()))
    elif operation == "part":
        part(**options)
    else:
        join(**options)

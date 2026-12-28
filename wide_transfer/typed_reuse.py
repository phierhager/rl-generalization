"""Verify and carry forward third-panel shards unaffected by the cap correction."""

import argparse
from pathlib import Path
from shutil import copyfile

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import read_records
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.typed_study import DRAW_BASE, DRAWS, FAMILIES, REGIMES, SHARDS, lock


ORIGINAL_RUN = 47672181166
ORIGINAL_COMMIT = "f5efa74d90f9abb6bdce4dc1e1da2cb5795749de"
ORIGINAL_LOCK = "138a97d4171001f25ff49497414242df011359448e737921c5432a152682b882"


def reuse(family, shard, directory, output):
    source = directory / f"{family}-{shard}.jsonl.gz"
    original = read_json(source.with_suffix(".json"))
    digest = file_hash(source)
    if original["sha256"] != digest or original["lock"] != ORIGINAL_LOCK:
        raise ValueError(f"{source.name} does not match the initial panel seal")
    expected = {(family, regime, draw) for regime in REGIMES
                for draw in range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)}
    seen = set()
    for row in read_records(source):
        key = row["family"], row["regime"], row["draw"]
        if key in seen:
            raise ValueError(f"duplicate draw in the source shard: {key}")
        if row["learner"]["spent"] != row["cutoff"] + BUDGET.lease or row["learner"]["blocked"]:
            raise ValueError(f"the original draw has an invalid interaction history: {key}")
        seen.add(key)
    if seen != expected or original["rows"] != len(expected):
        raise ValueError(f"{source.name} does not contain its registered draws")
    output.mkdir(parents=True, exist_ok=True)
    target = output / source.name
    copyfile(source, target)
    write_json(target.with_suffix(".json"), dict(sha256=digest, lock=lock(), rows=len(seen)))
    write_json(output / "reused-from.json", dict(run=ORIGINAL_RUN, commit=ORIGINAL_COMMIT, source=original))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", choices=range(SHARDS), type=int, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reuse(args.family, args.shard, args.input, args.output)

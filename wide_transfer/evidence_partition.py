"""Repartition registered draws for execution on shorter Actions jobs."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, write_json
from online_study.__main__ import compressed_records
from wide_transfer.evidence_study import DRAW_BASE, DRAWS, FAMILIES, REGIMES, SHARDS, case, lock


PARTS = 3


def partition(family, shard, segment, output):
    draw_ids = range(DRAW_BASE + shard, DRAW_BASE + DRAWS, SHARDS)
    selected = draw_ids[segment::PARTS]
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}-segment{segment}.jsonl.gz"
    digest = lock()
    with compressed_records(path) as write:
        for draw in selected:
            for mode in REGIMES:
                write(case(family, mode, draw))
    write_json(path.with_suffix(".json"), dict(sha256=file_hash(path), lock=digest, rows=len(selected) * len(REGIMES)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    parser.add_argument("--segment", type=int, choices=range(PARTS), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    partition(args.family, args.shard, args.segment, args.output)

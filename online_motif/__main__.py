"""Reproduce the repeated-subplan study in paired CPU shards."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_study.__main__ import ROOT, compressed_records, dependencies, read_records, verify_files

from .report import markdown, score, summarize
from .study import FAMILIES, HORIZONS, SEEDS, SMOKE_SEEDS, freeze_case


def source_hashes():
    paths = sorted((ROOT / "online_motif").glob("*.py")) + sorted((ROOT / "online_study").glob("*.py"))
    paths.extend(ROOT / name for name in ("ONLINE_MOTIF_PROTOCOL.md", ".github/workflows/motif.yml",
                                          "confirmatory/report.py", "confirmatory/requirements-core.txt"))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def run_shard(output, family, horizon, index, shards, smoke=False):
    seeds = SMOKE_SEEDS if smoke else SEEDS
    if not 0 <= index < shards <= len(seeds):
        raise ValueError("shard falls outside the registered seed partition")
    assigned = tuple(seeds[index::shards])
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen.jsonl.gz"
    with compressed_records(frozen) as write:
        for seed in assigned:
            write(freeze_case(family, horizon, seed, smoke))
    settings = dict(family=family, horizon=horizon, shard=index, shards=shards, smoke=smoke,
                    sources=source_hashes(), dependencies=dependencies())
    manifest = output / "freeze.json"
    write_json(manifest, dict(**settings, hashes={frozen.name: file_hash(frozen)}))
    digest = file_hash(manifest)
    evaluate(output, digest)


def evaluate(output, digest):
    manifest = output / "freeze.json"
    if file_hash(manifest) != digest:
        raise ValueError("freeze manifest hash mismatch")
    settings = read_json(manifest)
    if settings["sources"] != source_hashes() or settings["dependencies"] != dependencies():
        raise ValueError("scorer differs from the frozen source or dependencies")
    verify_files(output, settings["hashes"])
    seeds = SMOKE_SEEDS if settings["smoke"] else SEEDS
    assigned = seeds[settings["shard"]::settings["shards"]]
    rows = []
    for seed, case in zip(assigned, read_records(output / "frozen.jsonl.gz"), strict=True):
        if (case["family"], case["horizon"], case["seed"]) != (settings["family"], settings["horizon"], seed):
            raise ValueError("frozen records differ from the seed partition")
        rows.extend(score(case))
    write_csv(output / "observations.csv", rows)
    write_json(output / "score.json", dict(freeze_sha=digest, hashes={"observations.csv": file_hash(output / "observations.csv")}))


def report(output, inputs):
    seen = set()
    shared = None
    rows = []
    for path in sorted(inputs.rglob("score.json")):
        shard = path.parent
        record = read_json(path)
        manifest = shard / "freeze.json"
        if file_hash(manifest) != record["freeze_sha"]:
            raise ValueError("scored shard has a different freeze manifest")
        settings = read_json(manifest)
        signature = tuple(settings[field] for field in ("shards", "smoke", "sources", "dependencies"))
        if shared is None:
            shared = signature
        if shared != signature:
            raise ValueError("shards combine incompatible study configurations")
        key = tuple(settings[field] for field in ("family", "horizon", "shard"))
        if key in seen:
            raise ValueError(f"duplicate shard {key}")
        seen.add(key)
        verify_files(shard, record["hashes"])
        rows.extend(read_csv(shard / "observations.csv"))
    if shared is None:
        raise ValueError("provide at least one scored shard")
    shards, smoke, _, _ = shared
    expected = {(family, horizon, index) for family in FAMILIES for horizon in HORIZONS for index in range(shards)}
    if seen != expected:
        raise ValueError(f"incomplete or unexpected shards: {sorted(seen ^ expected)}")
    aggregates, comparisons, summary = summarize(rows, smoke)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "observations.csv", rows)
    write_csv(output / "curves.csv", aggregates)
    write_csv(output / "comparisons.csv", comparisons)
    write_json(output / "summary.json", summary)
    (output / "report.md").write_text(markdown(aggregates, comparisons, summary), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "shard", "report"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--horizon", type=int, choices=HORIZONS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.stage == "smoke":
        for family in FAMILIES:
            for horizon in HORIZONS:
                shard = args.output_dir / "shards" / f"{family}-{horizon}"
                run_shard(shard, family, horizon, 0, 1, smoke=True)
        report(args.output_dir / "report", args.output_dir / "shards")
    elif args.stage == "shard":
        if args.family is None or args.horizon is None:
            parser.error("shard requires a family and horizon")
        run_shard(args.output_dir, args.family, args.horizon, args.shard, args.shards)
    else:
        if args.input_dir is None:
            parser.error("report requires an input directory")
        report(args.output_dir, args.input_dir)


if __name__ == "__main__":
    main()

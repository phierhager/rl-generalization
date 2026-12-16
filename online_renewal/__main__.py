"""Freeze, score, and aggregate the certificate renewal study."""

import argparse
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_study.__main__ import ROOT, compressed_records, dependencies, read_records, verify_files

from .report import markdown, score, summarize
from .study import REGISTERED_SEEDS, SMOKE_SEEDS, run_case
from .worlds import FAMILIES, HORIZONS, SCENARIOS


TABLES = ("cases.csv", "releases.csv")


def sources():
    paths = sorted((ROOT / "online_renewal").glob("*.py"))
    paths.extend(ROOT / name for name in ("ONLINE_REVALIDATION_PROTOCOL.md", ".github/workflows/renewal.yml",
                                          "confirmatory/requirements-core.txt", "confirmatory/report.py",
                                          "confirmatory/study.py", "online_study/learning.py", "online_study/worlds.py",
                                          "online_study/experiment.py", "online_study/__main__.py"))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def tasks(family, horizon, shard, shards, smoke):
    seeds = SMOKE_SEEDS if smoke else REGISTERED_SEEDS
    if not 0 <= shard < shards <= len(seeds):
        raise ValueError("shard falls outside the registered seed partition")
    for seed in seeds[shard::shards]:
        for scenario in SCENARIOS:
            yield family, horizon, seed, scenario


def freeze(output, family, horizon, shard, shards, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen.jsonl.gz"
    with compressed_records(frozen) as write:
        for task in tasks(family, horizon, shard, shards, smoke):
            write(run_case(*task, smoke))
    manifest = dict(family=family, horizon=horizon, shard=shard, shards=shards, smoke=smoke,
                    sources=sources(), dependencies=dependencies(), hashes={frozen.name: file_hash(frozen)})
    write_json(output / "freeze.json", manifest)
    return file_hash(output / "freeze.json")


def evaluate(output, digest):
    manifest_file = output / "freeze.json"
    if file_hash(manifest_file) != digest:
        raise ValueError("freeze manifest hash mismatch")
    manifest = read_json(manifest_file)
    if manifest["sources"] != sources() or manifest["dependencies"] != dependencies():
        raise ValueError("scorer differs from the frozen source or dependencies")
    verify_files(output, manifest["hashes"])
    expected = tasks(*(manifest[key] for key in ("family", "horizon", "shard", "shards", "smoke")))
    tables = [[], []]
    for case, task in zip(read_records(output / "frozen.jsonl.gz"), expected, strict=True):
        if tuple(case[key] for key in ("family", "horizon", "seed", "scenario")) != task:
            raise ValueError("frozen records differ from the seed partition")
        for table, rows in zip(tables, score(case), strict=True):
            table.extend(rows)
    for table, name in zip(tables, TABLES, strict=True):
        write_csv(output / name, table)
    write_json(output / "score.json", dict(freeze_sha=digest, hashes={name: file_hash(output / name) for name in TABLES}))


def report(output, inputs):
    configuration = None
    seen = set()
    tables = [[], []]
    for score_file in sorted(inputs.rglob("score.json")):
        directory = score_file.parent
        scored = read_json(score_file)
        freeze_file = directory / "freeze.json"
        if file_hash(freeze_file) != scored["freeze_sha"]:
            raise ValueError("scored shard has a different freeze manifest")
        manifest = read_json(freeze_file)
        settings = tuple(manifest[key] for key in ("smoke", "shards", "sources", "dependencies"))
        if configuration is None:
            configuration = settings
        if settings != configuration:
            raise ValueError("shards combine incompatible study configurations")
        key = tuple(manifest[field] for field in ("family", "horizon", "shard"))
        if key in seen:
            raise ValueError(f"duplicate shard {key}")
        seen.add(key)
        verify_files(directory, scored["hashes"])
        for table, name in zip(tables, TABLES, strict=True):
            table.extend(read_csv(directory / name))
    if configuration is None:
        raise ValueError("provide at least one scored shard")
    smoke, shards, _, _ = configuration
    expected = {(family, horizon, shard) for family in FAMILIES for horizon in HORIZONS for shard in range(shards)}
    if seen != expected:
        raise ValueError(f"incomplete or unexpected shards: {sorted(seen ^ expected)}")
    risk, retention, timing, summary = summarize(tables[0], smoke)
    output.mkdir(parents=True, exist_ok=True)
    for table, name in zip((*tables, risk, retention, timing), (*TABLES, "risk.csv", "retention.csv", "timing.csv"),
                           strict=True):
        write_csv(output / name, table)
    write_json(output / "summary.json", summary)
    (output / "report.md").write_text(markdown(risk, retention, timing, summary), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("smoke", "freeze", "evaluate", "report"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--horizon", choices=HORIZONS, type=int)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--freeze-sha")
    args = parser.parse_args()
    output = args.output_dir
    if args.stage == "smoke":
        for family in FAMILIES:
            for horizon in HORIZONS:
                shard = output / "shards" / f"{family}-{horizon}"
                evaluate(shard, freeze(shard, family, horizon, 0, 1, smoke=True))
        report(output / "report", output / "shards")
    elif args.stage == "freeze":
        if args.family is None or args.horizon is None:
            parser.error("freeze requires --family and --horizon")
        print(freeze(output, args.family, args.horizon, args.shard, args.shards))
    elif args.stage == "evaluate":
        if not args.freeze_sha:
            parser.error("evaluate requires --freeze-sha")
        evaluate(output, args.freeze_sha)
    else:
        if args.input_dir is None:
            parser.error("report requires --input-dir")
        report(output, args.input_dir)


if __name__ == "__main__":
    main()

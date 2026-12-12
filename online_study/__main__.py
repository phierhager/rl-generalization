"""Actions stages for development, held-out learning, scoring, and reporting."""

import argparse
import gzip
import io
import json
from contextlib import contextmanager
from pathlib import Path

from confirmatory.study import file_hash, package_versions, read_csv, read_json, write_csv, write_json

from .experiment import FULL_SEEDS, METHODS, SMOKE_SEEDS, development_prior, interact
from .report import markdown, score, summarize
from .worlds import FAMILIES, HORIZONS, SCENARIOS


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_TABLES = ("checkpoints.csv", "interventions.csv", "decisions.csv")


def sources():
    paths = sorted((ROOT / "online_study").glob("*.py"))
    paths.extend(ROOT / name for name in ("ONLINE_PROTOCOL.md", ".github/workflows/frontier.yml",
                                          "confirmatory/requirements-core.txt"))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def dependencies():
    return {name: version for name, version in package_versions().items() if name in ("numpy", "scipy")}


@contextmanager
def compressed_records(path):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as zipped:
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="\n") as stream:
            def write(record):
                stream.write(json.dumps(record, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n")

            yield write
    temp.replace(path)


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def develop(output, smoke=False):
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "prior.json", dict(profile="smoke" if smoke else "registered", sources=sources(),
                                          dependencies=dependencies(), weights=development_prior(smoke)))


def combinations_for(family, horizon, shard, shards, smoke):
    seeds = SMOKE_SEEDS if smoke else FULL_SEEDS
    for seed in list(seeds)[shard::shards]:
        for scenario in SCENARIOS:
            for method in METHODS if scenario == "stationary" else ("directed",):
                yield family, horizon, seed, scenario, method


def learn(output, prior_dir, family, horizon, shard, shards, smoke=False):
    if not 0 <= shard < shards <= len(SMOKE_SEEDS if smoke else FULL_SEEDS):
        raise ValueError("shard must be within the registered seed partition")
    prior_file = prior_dir / "prior.json"
    prior = read_json(prior_file)
    profile = "smoke" if smoke else "registered"
    if prior["sources"] != sources() or prior["profile"] != profile or prior["dependencies"] != dependencies():
        raise ValueError("development artifact differs from the current source, dependencies, or requested profile")
    output.mkdir(parents=True, exist_ok=True)
    policy_path, trace_path = output / "controllers.jsonl.gz", output / "trajectories.jsonl.gz"
    with compressed_records(policy_path) as write_policy, compressed_records(trace_path) as write_trace:
        for task in combinations_for(family, horizon, shard, shards, smoke):
            def trace(record):
                write_trace(dict(task=task, **record))

            write_policy(interact(*task, prior["weights"], smoke, trace))
    manifest = dict(family=family, horizon=horizon, shard=shard, shards=shards, profile=profile,
                    prior_sha=file_hash(prior_file), sources=prior["sources"], dependencies=prior["dependencies"],
                    hashes={path.name: file_hash(path) for path in (policy_path, trace_path)})
    write_json(output / "freeze.json", manifest)
    return file_hash(output / "freeze.json")


def verify_files(root, hashes):
    for name, digest in hashes.items():
        if name != Path(name).name or file_hash(root / name) != digest:
            raise ValueError(f"frozen artifact hash mismatch for {name}")


def evaluate(output, freeze_sha):
    if file_hash(output / "freeze.json") != freeze_sha:
        raise ValueError("freeze manifest hash mismatch")
    manifest = read_json(output / "freeze.json")
    if manifest["sources"] != sources() or manifest["dependencies"] != dependencies():
        raise ValueError("scorer source or dependencies differ from the frozen experiment")
    verify_files(output, manifest["hashes"])
    smoke = manifest["profile"] == "smoke"
    expected = combinations_for(manifest["family"], manifest["horizon"], manifest["shard"], manifest["shards"], smoke)
    tables = ([], [], [])
    for task, run in zip(expected, read_records(output / "controllers.jsonl.gz"), strict=True):
        actual = tuple(run[field] for field in ("family", "horizon", "seed", "scenario", "method"))
        if actual != task:
            raise ValueError("held-out controller records do not match partition")
        for table, rows in zip(tables, score(run), strict=True):
            table.extend(rows)
    for table, name in zip(tables, OUTPUT_TABLES, strict=True):
        write_csv(output / name, table)
    write_json(output / "score.json", dict(freeze_sha=freeze_sha,
                                          hashes={name: file_hash(output / name) for name in OUTPUT_TABLES}))


def report(output, inputs):
    tables = ([], [], [])
    seen = set()
    configuration = None
    for path in sorted(inputs.rglob("score.json")):
        directory = path.parent
        scored = read_json(path)
        manifest_path = directory / "freeze.json"
        if file_hash(manifest_path) != scored["freeze_sha"]:
            raise ValueError("scored shard has a different freeze manifest")
        manifest = read_json(manifest_path)
        settings = tuple(manifest[field] for field in ("profile", "shards", "prior_sha", "sources", "dependencies"))
        if configuration is None:
            configuration = settings
        if configuration != settings:
            raise ValueError("scored shards combine different experiment configurations")
        key = (manifest["family"], manifest["horizon"], manifest["shard"])
        if key in seen:
            raise ValueError(f"duplicate shard {key}")
        seen.add(key)
        verify_files(directory, scored["hashes"])
        for table, name in zip(tables, OUTPUT_TABLES, strict=True):
            table.extend(read_csv(directory / name))
    if configuration is None:
        raise ValueError("provide at least one scored shard")
    smoke, shards = configuration[0] == "smoke", configuration[1]
    expected = {(family, horizon, shard) for family in FAMILIES for horizon in HORIZONS for shard in range(shards)}
    if seen != expected:
        raise ValueError(f"incomplete or unexpected experiment shards: {sorted(seen ^ expected)}")
    curves, risks, summary = summarize(*tables, smoke)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip((*OUTPUT_TABLES, "curves.csv", "risk.csv"), (*tables, curves, risks), strict=True):
        write_csv(output / name, table)
    write_json(output / "summary.json", summary)
    (output / "report.md").write_text(markdown(curves, risks, summary), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("smoke", "development", "learn", "evaluate", "report"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--development-dir", type=Path)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--freeze-sha")
    parser.add_argument("--family", choices=FAMILIES)
    parser.add_argument("--horizon", type=int, choices=HORIZONS)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    output = args.output_dir
    if args.stage == "smoke":
        prior = output / "development"
        develop(prior, smoke=True)
        for family in FAMILIES:
            for horizon in HORIZONS:
                shard = output / "shards" / f"{family}-{horizon}"
                evaluate(shard, learn(shard, prior, family, horizon, 0, 1, smoke=True))
        report(output / "report", output / "shards")
    elif args.stage == "development":
        develop(output)
    elif args.stage == "learn":
        if args.development_dir is None or args.family is None or args.horizon is None:
            parser.error("learn requires --development-dir, --family, and --horizon")
        print(learn(output, args.development_dir, args.family, args.horizon, args.shard, args.shards))
    elif args.stage == "evaluate":
        if args.freeze_sha is None:
            parser.error("evaluate requires --freeze-sha")
        evaluate(output, args.freeze_sha)
    else:
        if args.input_dir is None:
            parser.error("report requires --input-dir")
        report(output, args.input_dir)


if __name__ == "__main__":
    main()

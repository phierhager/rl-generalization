"""Freeze, shard, and report paired online experiments without combining seed sets."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, dependencies, read_records, verify_files


@dataclass(frozen=True)
class Study:
    name: str
    families: tuple[str, ...]
    horizons: tuple[int, ...]
    regimes: tuple[str, ...]
    seeds: range
    smoke_seeds: range
    sources: Callable[[], dict]
    freeze_case: Callable[[str, int, int, str, bool], dict]
    score: Callable[[dict], list[dict]]
    summarize: Callable[[list[dict], bool], tuple[dict, dict, str]]

    def run_shard(self, output, family, horizon, index, shards, smoke=False):
        seeds = self.smoke_seeds if smoke else self.seeds
        if not 0 <= index < shards <= len(seeds):
            raise ValueError("shard falls outside the registered seed partition")
        settings = dict(study=self.name, family=family, horizon=horizon, shard=index, shards=shards, smoke=smoke,
                        sources=self.sources(), dependencies=dependencies())
        assigned = seeds[index::shards]
        output.mkdir(parents=True, exist_ok=True)
        frozen = output / "frozen.jsonl.gz"
        with compressed_records(frozen) as write:
            for seed, regime in product(assigned, self.regimes):
                write(self.freeze_case(family, horizon, seed, regime, smoke))
        manifest = output / "freeze.json"
        settings["hashes"] = {frozen.name: file_hash(frozen)}
        write_json(manifest, settings)
        seal = file_hash(manifest)
        verify_files(output, settings["hashes"])
        rows = []
        for case, (seed, regime) in zip(read_records(frozen), product(assigned, self.regimes), strict=True):
            if (case["family"], case["horizon"], case["seed"], case["regime"]) != (family, horizon, seed, regime):
                raise ValueError("frozen task differs from the seed partition")
            rows.extend(self.score(case))
        observations = output / "observations.csv"
        write_csv(observations, rows)
        write_json(output / "score.json", dict(freeze_sha=seal, hashes={observations.name: file_hash(observations)}))

    def report(self, output, inputs):
        catalog, rows, configuration = set(), [], None
        for path in sorted(inputs.rglob("score.json")):
            shard = path.parent
            record = read_json(path)
            manifest = shard / "freeze.json"
            if file_hash(manifest) != record["freeze_sha"]:
                raise ValueError("scored shard has a different freeze manifest")
            settings = read_json(manifest)
            signature = tuple(settings[field] for field in ("study", "shards", "smoke", "sources", "dependencies"))
            if configuration is None:
                configuration = signature
            if configuration != signature or settings["study"] != self.name:
                raise ValueError("shards combine incompatible study configurations")
            key = tuple(settings[field] for field in ("family", "horizon", "shard"))
            if key in catalog:
                raise ValueError(f"duplicate shard {key}")
            catalog.add(key)
            verify_files(shard, record["hashes"])
            rows.extend(read_csv(shard / "observations.csv"))
        if configuration is None:
            raise ValueError("provide at least one scored shard")
        _, shards, smoke, _, _ = configuration
        expected = set(product(self.families, self.horizons, range(shards)))
        if catalog != expected:
            raise ValueError(f"incomplete or unexpected shards: {sorted(catalog ^ expected)}")
        tables, summary, markdown = self.summarize(rows, smoke)
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "observations.csv", rows)
        for name, table in tables.items():
            write_csv(output / name, table)
        write_json(output / "summary.json", summary)
        (output / "report.md").write_text(markdown, encoding="utf-8")

    def cli(self):
        parser = argparse.ArgumentParser(description=self.name)
        parser.add_argument("--stage", choices=("smoke", "shard", "report"), required=True)
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--input-dir", type=Path)
        parser.add_argument("--family", choices=self.families)
        parser.add_argument("--horizon", type=int, choices=self.horizons)
        parser.add_argument("--shard", type=int, default=0)
        parser.add_argument("--shards", type=int, default=1)
        args = parser.parse_args()
        if args.stage == "smoke":
            for family, horizon in product(self.families, self.horizons):
                shard = args.output_dir / "shards" / f"{family}-{horizon}"
                self.run_shard(shard, family, horizon, 0, 1, smoke=True)
            self.report(args.output_dir / "report", args.output_dir / "shards")
        elif args.stage == "shard":
            if args.family is None or args.horizon is None:
                parser.error("shard requires a family and horizon")
            self.run_shard(args.output_dir, args.family, args.horizon, args.shard, args.shards)
        else:
            if args.input_dir is None:
                parser.error("report requires an input directory")
            self.report(args.output_dir, args.input_dir)

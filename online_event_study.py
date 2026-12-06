"""Freeze, evaluate, and report the post-delivery probing study."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.report import mean_interval, risk_interval
from confirmatory.study import file_hash, read_csv, read_json, write_csv, write_json
from online_event import (FAMILIES, HORIZONS, METHODS, REGIMES, SEEDS, SMOKE_SEEDS, PhasePlan,
                          exact_evaluation, freeze_case, task)
from online_study.__main__ import ROOT, compressed_records, dependencies, read_records, verify_files
from online_study.experiment import identifier
from online_study.learning import ALPHA, Controller
from online_study.report import known_value
from online_study.worlds import REFERENCE_RETURN, State


def score(case):
    keys = ("family", "horizon", "seed", "regime")
    labels = {key: case[key] for key in keys}
    world = task(*(labels[key] for key in keys))
    oracle_gain = known_value(world) - REFERENCE_RETURN
    if oracle_gain < 0.75 - 1e-10:
        raise ValueError("registered oracle value falls below the bound required for normalized inference")
    arms = []
    for method, arm in case["arms"].items():
        candidate_values = {}
        deployed_actions = set()
        for key, data in arm["candidates"].items():
            if identifier(data) != arm["candidate_sha"][key]:
                raise ValueError("frozen candidate hash mismatch")
            candidate = Controller.restore(data, labels["horizon"]) if key == "ordinary" else PhasePlan.restore(data)
            value, actions = exact_evaluation(candidate, world)
            candidate_values[key] = value - REFERENCE_RETURN
            if key == arm["selected"]:
                deployed_actions = actions
        audit = arm["audit"]
        gain = candidate_values[arm["selected"]]
        approved = audit["bound"] > 0
        contested = arm["contested"]
        contested_gain = (world.advance(State(), contested[0], labels["horizon"])[1].reward
                          - REFERENCE_RETURN) if contested else None
        arms.append(dict(**labels, method=method, selected=arm["selected"],
                         best=max(0.0, *candidate_values.values()), gain=gain,
                         certified=gain / oracle_gain if approved and oracle_gain > 0 else 0.0,
                         oracle_gain=oracle_gain, approved=approved, harmed=approved and gain < -1e-12,
                         probes=arm["probe_steps"], dedicated=arm["dedicated"],
                         first_productive=arm["first_productive"],
                         post_event=arm["post_event"], pairs=len(audit["pairs"]), audit_spent=audit["spent"],
                         violations=audit["violations"], contested_gain=contested_gain,
                         contested_approved=bool(approved and deployed_actions.intersection(contested))))
    return arms


def summarize(rows, smoke):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["horizon"], row["regime"], row["method"]].append(row)
    main = [key for key in groups if key[2] in ("stationary", "response_change")]
    aggregates = []
    comparisons = []
    for key in sorted(main):
        family, horizon, regime, method = key
        group = groups[key]
        approved = sum(item["approved"] in (True, "True") for item in group)
        harmed = sum(item["harmed"] in (True, "True") for item in group)
        aggregates.append(dict(family=family, horizon=horizon, regime=regime, method=method,
                               certified=mean(float(row["certified"]) for row in group), approved=approved,
                               harmed=harmed, unconditional_upper=risk_interval(harmed, len(group), ALPHA / (2 * len(main)))[1],
                               conditional_upper=risk_interval(harmed, approved, ALPHA / (2 * len(main)))[1],
                               post_event=mean(int(row["post_event"]) for row in group),
                               dedicated=mean(int(row["dedicated"]) for row in group)))
        if method != "after_event":
            continue
        control = {item["seed"]: item for item in groups[family, horizon, regime, "continued"]}
        lift = [float(item["certified"]) - float(control[item["seed"]]["certified"]) for item in group]
        lower = mean_interval(lift, -4 / 3, 4 / 3, ALPHA / (len(main) // len(METHODS)))[0]
        comparisons.append(dict(family=family, horizon=horizon, regime=regime, draws=len(group), lift=mean(lift), lower=lower))
    gates = dict(changed=all(row["lower"] >= 0.10 for row in comparisons if row["regime"] == "response_change"),
                 stationary=all(row["lower"] >= -0.05 for row in comparisons if row["regime"] == "stationary"),
                 harm=all(max(row["unconditional_upper"], row["conditional_upper"]) <= 0.05
                          for row in aggregates if row["method"] == "after_event"),
                 abstention=not any(row["contested_approved"] in (True, "True") for row in rows),
                 envelope=not any(int(row["violations"]) for row in rows))
    summary = dict(profile="smoke" if smoke else "registered", arms=len(rows), gates=gates if not smoke else None)
    return aggregates, comparisons, summary


def sources():
    paths = [ROOT / name for name in ("online_event.py", "online_event_study.py", "online_interventions.py",
                                     "ONLINE_EVENT_PROTOCOL.md", ".github/workflows/event.yml",
                                     "confirmatory/report.py", "confirmatory/requirements-core.txt")]
    for package in ("online_study", "online_motif"):
        paths.extend(sorted((ROOT / package).glob("*.py")))
    return {str(path.relative_to(ROOT)): file_hash(path) for path in paths}


def run_shard(output, family, horizon, index, shards, smoke=False):
    seeds = SMOKE_SEEDS if smoke else SEEDS
    if not 0 <= index < shards <= len(seeds):
        raise ValueError("shard falls outside the registered seed partition")
    output.mkdir(parents=True, exist_ok=True)
    frozen = output / "frozen.jsonl.gz"
    with compressed_records(frozen) as write:
        for seed in seeds[index::shards]:
            for regime in REGIMES:
                write(freeze_case(family, horizon, seed, regime, smoke))
    manifest = output / "freeze.json"
    settings = dict(family=family, horizon=horizon, shard=index, shards=shards, smoke=smoke,
                    sources=sources(), dependencies=dependencies(), hashes={frozen.name: file_hash(frozen)})
    write_json(manifest, settings)
    seal = file_hash(manifest)
    verify_files(output, settings["hashes"])
    expected = ((seed, regime) for seed in seeds[index::shards] for regime in REGIMES)
    rows = []
    for case, (seed, regime) in zip(read_records(frozen), expected, strict=True):
        if (case["family"], case["horizon"], case["seed"], case["regime"]) != (family, horizon, seed, regime):
            raise ValueError("frozen task differs from the seed partition")
        rows.extend(score(case))
    observations = output / "observations.csv"
    write_csv(observations, rows)
    write_json(output / "score.json", dict(freeze_sha=seal, hashes={observations.name: file_hash(observations)}))


def report(output, inputs):
    catalog, rows, configuration = set(), [], None
    for path in sorted(inputs.rglob("score.json")):
        shard = path.parent
        record = read_json(path)
        manifest = shard / "freeze.json"
        if file_hash(manifest) != record["freeze_sha"]:
            raise ValueError("scored shard has a different freeze manifest")
        settings = read_json(manifest)
        signature = tuple(settings[field] for field in ("shards", "smoke", "sources", "dependencies"))
        if configuration is None:
            configuration = signature
        if configuration != signature:
            raise ValueError("shards combine incompatible study configurations")
        key = tuple(settings[field] for field in ("family", "horizon", "shard"))
        if key in catalog:
            raise ValueError(f"duplicate shard {key}")
        catalog.add(key)
        verify_files(shard, record["hashes"])
        rows.extend(read_csv(shard / "observations.csv"))
    if configuration is None:
        raise ValueError("provide at least one scored shard")
    shards, smoke, _, _ = configuration
    expected = {(family, horizon, index) for family in FAMILIES for horizon in HORIZONS for index in range(shards)}
    if catalog != expected:
        raise ValueError(f"incomplete or unexpected shards: {sorted(catalog ^ expected)}")
    aggregates, comparisons, summary = summarize(rows, smoke)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "observations.csv", rows)
    write_csv(output / "curves.csv", aggregates)
    write_csv(output / "comparisons.csv", comparisons)
    write_json(output / "summary.json", summary)
    lines = ["# Exploration after a productive event", "", f"Profile **{summary['profile']}**. Scored {summary['arms']:,} arms.",
             "", "| Family | Horizon | Regime | Certified gain lift | Lower bound |",
             "| --- | ---: | --- | ---: | ---: |"]
    lines.extend(f"| {r['family']} | {r['horizon']} | {r['regime']} | {r['lift']:+.3f} | {r['lower']:+.3f} |"
                 for r in comparisons)
    if summary["gates"] is not None:
        lines.extend(["", "## Registered gates", ""])
        lines.extend(f"- {key.capitalize()} {'passed' if result else 'fell short'}" for key, result in summary["gates"].items())
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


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

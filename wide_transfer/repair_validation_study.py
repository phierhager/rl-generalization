"""Run the frozen challenge-validation comparison on registered environments."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from scipy.stats import binom

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.guarded_study import matrix, validate_record
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_stress import CHALLENGE_ROUNDS, EXTRA_EPISODES, ORDINARY_ROUNDS, options
from wide_transfer.repair_challenge_validation import ASSAY_ALPHA, MAX_PROBES, SEARCH_PAIRS, VALIDATION_PAIRS
from wide_transfer.repair_validation_evaluation import verdict
from wide_transfer.repair_validation_transfer import ARMS
from wide_transfer.reset_role_evaluation import schedule


def validate(panel, row, identity):
    family, regime, draw = identity
    switch, clocks = schedule(f"{panel.namespace}:{family}:{draw}")
    arms = row["arms"]
    if (identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch
            or tuple(row["clocks"]) != clocks or set(arms) != set(ARMS)):
        raise ValueError(f"a repair challenge identity or interaction clock changed on {identity}")
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"an unprotected control issued a command on {identity}")
        return
    ordinary, challenged = (arms[arm] for arm in ARMS)
    if (any(ordinary[field] != challenged[field] for field in ("selected", "initial_proof", "initial_time"))
            or ordinary["alarms"][:1] != challenged["alarms"][:1]
            or (ordinary["repair"] is None) != (challenged["repair"] is None)):
        raise ValueError(f"the screening arms differed before the first repair on {identity}")
    baseline, witness = row["baseline"], row["witness"]
    ceiling = panel.ceiling(family, regime)
    if (row["ceiling"] != ceiling or not spec.baseline <= baseline["minimum"] <= baseline["value"] <= ceiling <= 1.
            or not spec.baseline <= witness["minimum"] <= witness["value"] <= ceiling):
        raise ValueError(f"the independent oracle brackets or reference were invalid on {identity}")
    for record in arms.values():
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)
    if ordinary["repair"] is None:
        return
    first, second = ordinary["repair"], challenged["repair"]
    if (any(first[field] != second[field] for field in ("start", "selection", "primary", "screen", "screened", "assay"))
            or any(first["screen"][field] != second["screen"][field] for field in ("candidates", "viable", "episodes"))):
        raise ValueError(f"the repair nominees or episode counts differed before screening on {identity}")
    for arm, repair in zip(ARMS, (first, second), strict=True):
        screen = repair["screen"]
        bank = options(normalized(repair["primary"]))
        viable, survivors = screen["viable"], tuple(map(normalized, screen["survivors"]))
        expected = (len(bank) + 1) * ORDINARY_ROUNDS + viable * CHALLENGE_ROUNDS if bank else 0
        screened = normalized(repair["screened"])
        if (not len(bank) == screen["candidates"] or not 0 <= len(survivors) == screen["passed"] <= viable <= len(bank)
                or not set(survivors) <= set(bank) or not len(set(survivors)) == len(survivors)
                or screen["episodes"] != expected or not 0 <= expected <= EXTRA_EPISODES
                or (screened is None) != (not survivors)
                or (screened is not None and screened not in survivors)):
            raise ValueError(f"the protected stress allocation did not match the registered bank on {identity}")
        assay = repair["assay"]
        if (assay is None) != (repair["primary"] is None):
            raise ValueError(f"the positive control did not run on the scheduled repair on {identity}")
        if assay is not None:
            validate_assay(assay, identity)
        allowed = arm == ARMS[0] or (assay is not None and assay["supported"])
        if repair["candidate"] != (repair["screened"] if allowed else None):
            raise ValueError(f"release did not follow the frozen challenge evidence on {identity}")


def validate_assay(assay, identity):
    probes = assay["probes"]
    if not 0 <= probes <= MAX_PROBES:
        raise ValueError(f"too many positive controls on {identity}")
    if not probes:
        if assay != dict(probes=0, control=None, search_effect=None, pairs=0, episodes=0, result=None, supported=False):
            raise ValueError(f"the unavailable assay claimed evidence on {identity}")
        return
    expected = 2 * (probes * SEARCH_PAIRS + VALIDATION_PAIRS)
    result = assay["result"]
    increased, decreased = result["challenge_only"], result["ordinary_only"]
    if (assay["pairs"] != VALIDATION_PAIRS or result["pairs"] != VALIDATION_PAIRS or assay["episodes"] != expected
            or assay["control"] is None or not 0 <= increased <= increased + decreased <= VALIDATION_PAIRS
            or not 0 <= decreased <= VALIDATION_PAIRS or not -1 <= result["lower_difference"] <= 1
            or result["rate_difference"] != (increased - decreased) / VALIDATION_PAIRS):
        raise ValueError(f"the positive control did not have its complete independent paired sample on {identity}")
    discordance = increased + decreased
    p = float(binom.sf(increased - 1, discordance, .5)) if discordance else 1.
    if result["positive_effect_p"] != p or assay["supported"] != (p <= ASSAY_ALPHA):
        raise ValueError(f"unexpected protected challenge confirmation on {identity}")

def normalized(plan):
    return None if plan is None else tuple((age, default, tuple(map(tuple, rules))) for age, default, rules in plan)


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    count = design.SHARDS[family]
    if not 0 <= shard < count:
        raise ValueError("the shard is outside the original challenge register")
    draws = (design.ENGINEERING,) if engineering else design.DRAWS[shard::count]
    regimes = design.PANEL.regimes(family)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{shard}.jsonl.gz"
    with compressed_records(path) as save:
        for regime, draw in product(regimes, draws):
            row = design.PANEL.case(family, regime, draw)
            validate(design.PANEL, row, (family, regime, draw))
            save(row)
    write_json(path.with_suffix(".json"), dict(lock=seal, rows=len(draws) * len(regimes), sha256=file_hash(path)))


def report(design, source, output):
    seal = design.lock()
    prescribed = {f"{job['family']}-{job['shard']}.jsonl.gz": job for job in matrix(design)["include"]}
    paths = sorted(source.rglob("*.jsonl.gz"))
    if len(paths) != len(prescribed) or {path.name for path in paths} != set(prescribed):
        raise ValueError("the challenge report requires every registered original shard exactly once")
    groups = {(family, law): [] for family in design.SHARDS for law in design.PANEL.regimes(family)}
    receipts = []
    for path in paths:
        family, shard = (prescribed[path.name][key] for key in ("family", "shard"))
        receipt, rows = verified_shard(path, seal)
        expected = set(product((family,), design.PANEL.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or repeated challenge draw {identity}")
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            groups[identity[:2]].append(row)
        if expected:
            raise ValueError(f"missing qualification records in {path.name}")
        receipts.append(dict(file=path.name, **receipt))
    cells = [cell for identity, rows in groups.items()
             for cell in design.PANEL.aggregate(*identity, sorted(rows, key=lambda row: row["draw"]))]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    write_json(output / "verdict.json", verdict(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registration", required=True)
    commands = parser.add_subparsers(dest="operation", required=True)
    commands.add_parser("matrix")
    generate_parser = commands.add_parser("generate")
    generate_parser.add_argument("--family", required=True)
    generate_parser.add_argument("--shard", type=int, required=True)
    generate_parser.add_argument("--output", type=Path, required=True)
    generate_parser.add_argument("--engineering", action="store_true")
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--source", type=Path, required=True)
    report_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    design = import_module(args.registration)
    if args.operation == "matrix":
        print(json.dumps(matrix(design)))
    elif args.operation == "generate":
        generate(design, args.family, args.shard, args.output, args.engineering)
    else:
        report(design, args.source, args.output)

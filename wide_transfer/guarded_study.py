"""Run the paired prospective qualification of pre-decision evidence checks."""

import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

from confirmatory.study import file_hash, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.guarded_evaluation import OUTER_DRAWS, QUALIFIED_LAWS, verdict
from wide_transfer.guarded_transfer import ARMS, OPERATIONAL, SCOPE_EPISODES
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_composition_transfer import TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.repair_bank import MAX_SCREEN
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.triggered_audit_transfer import CLOCK, PHASES


def matrix(design):
    design.lock()
    panel = design.PANEL
    qualified = [family for family, spec in panel.families.items() if spec.qualified]
    if (len(qualified) < 3 or panel.controls != 2 or len(design.DRAWS) != OUTER_DRAWS
            or design.ENGINEERING in design.DRAWS or set(design.SHARDS) != set(panel.families)
            or any(tuple(panel.regimes(family)) != QUALIFIED_LAWS for family in qualified)):
        raise ValueError("require three new mechanisms, six laws each, two refusals and the sealed evaluation schedule")
    jobs = []
    for family, count in design.SHARDS.items():
        if count < 1 or len(design.DRAWS) % count:
            raise ValueError("each shard count must evenly partition the registered draws")
        jobs.extend(dict(family=family, shard=shard) for shard in range(count))
    if len(jobs) > 256:
        raise ValueError("each registered job must fit on the single CI matrix")
    return dict(include=sorted(jobs, key=lambda job: (job["shard"], job["family"])))


def validate_proof(proof, count):
    if not (proof["scope_episodes"] == SCOPE_EPISODES and 0 <= proof["scope_losses"] <= SCOPE_EPISODES
            and proof["scope"] >= 0 and proof["audit_episodes"] == count - SCOPE_EPISODES
            and 0 <= proof["audit_disagreements"] <= proof["audit_episodes"]
            and all(0 <= proof[k] <= 1 for k in ("harm_upper", "conditional_harm_upper", "displacement_lower"))
            and (not proof["approved"] or proof["scope"] > 0)):
        raise ValueError("scope fitting and policy approval must have disjoint complete episodes")


def validate(panel, row, identity):
    family, regime, draw = identity
    switch, clocks = schedule(f"{panel.namespace}:{family}:{draw}")
    if (identity != (row["family"], row["regime"], row["draw"]) or row["switch"] != switch
            or tuple(row["clocks"]) != clocks or set(row["arms"]) != set(ARMS)):
        raise ValueError(f"the guarded identities or hidden clocks changed on {identity}")
    spec = panel.families[family]
    arms = row["arms"]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError(f"an unprotected control issued commands on {identity}")
        return
    if arms[ARMS[0]]["selected"] != arms[ARMS[1]]["selected"]:
        raise ValueError(f"the evidence check changed shared discovery on {identity}")
    baseline, witness = (row[key] for key in ("baseline", "witness"))
    ceiling = panel.ceiling(family, regime)
    if (row["ceiling"] != ceiling or not spec.baseline <= baseline["minimum"] <= baseline["value"] <= ceiling <= 1.
            or not spec.baseline <= witness["minimum"] <= witness["value"] <= ceiling):
        raise ValueError(f"invalid reference and oracle bracket on {identity}")
    for record in arms.values():
        validate_record(record, baseline, ceiling, spec.horizon, switch, clocks, identity)


def validate_record(rec, baseline, ceiling, horizon, switch, clocks, identity):
    raw, live, loss = (rec[key] for key in ("raw_losses", "live_times", "live_losses"))
    timeline, repairs = rec["timeline"], rec["repair"]
    launch = rec["initial_time"]
    if (rec["refused"] or not 0 < launch < switch <= rec["spent"] <= TOTAL
            or not all(sorted(set(times)) == list(times) and all(launch < time <= rec["spent"] for time in times)
                       for times in (raw, live, loss))
            or set(loss) != set(live) & set(raw) or rec["protected_losses"] != len(raw) - len(loss)
            or not len(live) <= rec["monitored_episodes"] or len(raw) > 2
            or list(timeline[0]) != [0, None]
            or sorted({p[0] for p in timeline}) != [p[0] for p in timeline]):
        raise ValueError(f"the complete episode ledger failed validation on {identity}")
    for start, end, remaining, changed, fell_below_floor in rec["scope_exits"]:
        if not (launch <= start < end <= rec["spent"] and 1 <= remaining <= horizon and 0 <= changed <= 3
                and fell_below_floor == (end in raw)):
            raise ValueError(f"an invalid pre-command withdrawal was recorded on {identity}")
    proof = rec["initial_proof"]
    if (live_at(timeline, launch) is not None) != bool(proof and proof["approved"]):
        raise ValueError(f"launch was inconsistent with its proof on {identity}")
    if proof is not None:
        if not CLOCK[1] - 16 <= proof["audit_episodes"] + SCOPE_EPISODES <= CLOCK[1]:
            raise ValueError(f"the initial screen exceeded its reserve on {identity}")
        validate_proof(proof, proof["audit_episodes"] + SCOPE_EPISODES)
    if repairs is not None:
        selected = repairs["selection"]["episodes"]
        if (not 0 <= selected <= MAX_SCREEN or not launch < repairs["start"] <= repairs["finish"] <= rec["spent"]
                or live_at(timeline, repairs["start"]) is not None
                or repairs["approved"] != bool(repairs["proof"] and repairs["proof"]["approved"])
                or (live_at(timeline, repairs["finish"]) is not None) != repairs["approved"]):
            raise ValueError(f"repair approval violated the independent allowance on {identity}")
        if repairs["proof"] is not None:
            validate_proof(repairs["proof"], CLOCK[1] - selected)
    if set(rec["scores"]) != set(PHASES):
        raise ValueError(f"missing prospective assessment clocks on {identity}")
    for phase, clock in zip(PHASES, clocks, strict=True):
        outcome = rec["scores"][phase]
        guarded = outcome["guarded"]
        gain = guarded["value"] - baseline["value"]
        if (outcome["active"] != (live_at(timeline, clock) is not None)
                or not 0 <= guarded["minimum"] <= guarded["value"] <= ceiling
                or outcome["offered_value"] != baseline["value"] + OPERATIONAL * gain
                or (not outcome["active"] and guarded != baseline)
                or (outcome["offered_harm"] and not guarded["harm"])
                or (outcome["offered_disagreement"] and not guarded["exposed"])):
            raise ValueError(f"the fresh offered mixture failed assessment on {identity}")


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    count = design.SHARDS[family]
    if not 0 <= shard < count:
        raise ValueError("the shard is outside the frozen registration")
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
        raise ValueError("require every original guarded shard exactly once")
    groups = {(family, law): [] for family in design.SHARDS for law in design.PANEL.regimes(family)}
    receipts = []
    for path in paths:
        family, shard = (prescribed[path.name][key] for key in ("family", "shard"))
        receipt, rows = verified_shard(path, seal)
        expected = set(product((family,), design.PANEL.regimes(family), design.DRAWS[shard::design.SHARDS[family]]))
        for row in rows:
            identity = row["family"], row["regime"], row["draw"]
            if identity not in expected:
                raise ValueError(f"unexpected or repeated guarded draw {identity}")
            expected.remove(identity)
            validate(design.PANEL, row, identity)
            groups[identity[:2]].append(row)
        if expected:
            raise ValueError(f"missing qualification draws in {path.name}")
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
    generate_parser.add_argument("--shard", required=True, type=int)
    generate_parser.add_argument("--output", required=True, type=Path)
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

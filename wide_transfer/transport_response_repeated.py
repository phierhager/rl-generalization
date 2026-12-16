"""Test frozen transport response across two edits on independent draws."""

import argparse
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer import transport_response_panel as design
from wide_transfer.adaptive_repeated_qualification import aggregate, chronological, schedule
from wide_transfer.adaptive_structure_learner import structure_kind
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.public_response_learner import kind
from wide_transfer.public_response_policy import KEY
from wide_transfer.response_repeated_study import phase
from wide_transfer.study import ticket_at
from wide_transfer.transport_response_evaluation import TransportResponseEvaluation
from wide_transfer.verify import ROOT


NAMESPACE = "external-transport-response-two-edits"
FAMILIES = tuple(design.WITNESSES)
SEQUENCES = {"objective_then_actions": ("objective", "actions"),
             "dynamics_then_observation": ("dynamics", "observation")}
DRAWS, SHARDS, ENGINEERING = range(1075300, 1075556), 32, 1075200
SOURCES = (".github/workflows/wide-transfer-transport-response-repeated.yml", "WIDE_TRANSFER_TRANSPORT_RESPONSE_REPEATED.md",
           "wide_transfer/transport_response_repeated.py", "wide_transfer/response_repeated_study.py",
           "wide_transfer/adaptive_repeated_qualification.py")
MANIFEST = ROOT / "wide_transfer" / "transport-response-repeated-lock.json"


def manifest():
    return dict(panel=design.lock(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def lock():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the transport-response repeated edit registration has changed")
    return file_hash(MANIFEST)


def matrix():
    lock()
    return dict(include=[dict(family=family, sequence=sequence, shard=shard)
                         for shard in range(SHARDS) for family in FAMILIES for sequence in SEQUENCES])


def transport_phase(learned, start, stop):
    signals = [item["signal"] for item in learned.get("response_monitors", ())
               if item["signal"] is not None and start <= item["signal"] < stop]
    updates = [cycle for cycle in learned["cycles"] if cycle.get("response_transport")
               and start <= cycle["start"] <= cycle["finish"] < stop]
    accepted = [cycle for cycle in updates if cycle["proof"]["bound"] > 0]
    return dict(phase(learned, start, stop), response_signal=min(signals, default=None),
                transport_start=min((cycle["start"] for cycle in updates), default=None),
                transport_update=min((cycle["finish"] for cycle in accepted
                                      if cycle["selected"] in ("transport_commands", "transport_dynamics")), default=None),
                transport_renewal=min((cycle["finish"] for cycle in accepted
                                       if cycle["selected"] == "checked_incumbent"), default=None))


def case(family, sequence, draw):
    seed, first, second, cutoff, at_first, at_second = schedule(family, draw, NAMESPACE)
    first_law, second_law = SEQUENCES[sequence]

    def construct(env, law, switch, identity):
        if switch:
            return chronological(design.NativeEpisodes, env, first_law, second_law, switch, second, identity)
        return design.NativeEpisodes(env, law, 0, identity)

    panel = TransportResponseEvaluation(NAMESPACE, design.FAMILIES, construct, design.regimes, design.oracle_bracket,
                                        design.enforced_floor)
    learned, _ = panel.learn(family, first_law, seed, first, True)
    records, tickets = learned["records"], learned["tickets"]

    def measure(time, law):
        key = ticket_at(tickets, time)
        policy = records.get(key)
        evaluated = panel.score(family, law, seed, policy)
        return evaluated["value"], kind(policy) or structure_kind(policy), key is not None, evaluated.get("shadow_value")

    before, before_kind, before_active, _ = measure(at_first, first_law)
    sampled, sampled_kind, sampled_active, sampled_shadow = measure(at_second, second_law)
    final, final_kind, final_active, final_shadow = measure(cutoff, second_law)
    floor = design.FAMILIES[family].baseline
    feasible, maximum = design.oracle_bracket(family, second_law, f"evaluation:{seed}")
    exposure = [ticket for ticket in tickets if ticket["start"] < min(ticket["end"], cutoff)]
    envelope_failure = any(event["stage"] == "envelope" and event["time"] <= cutoff for event in learned["alarms"])
    harmful = bool(exposure and (envelope_failure or any("deadline" not in records[ticket["policy"]] for ticket in exposure)))
    return dict(family=family, sequence=sequence, draw=draw, first=first, second=second, cutoff=cutoff, first_sample=at_first,
                second_sample=at_second, first_value=before, sampled=sampled, final=final, first_kind=before_kind,
                sampled_kind=sampled_kind, final_kind=final_kind, first_phase=transport_phase(learned, first, second),
                second_phase=transport_phase(learned, second, cutoff + 1), initialization=bool(learned["initial"]), first_active=before_active,
                sampled_active=sampled_active, final_active=final_active, sampled_shadow=sampled_shadow, final_shadow=final_shadow,
                active_first=ticket_at(tickets, first - 1) is not None, active_second=ticket_at(tickets, second - 1) is not None,
                paid_loss=learned["paid"]["loss"], exposed=bool(exposure), potential_harm=harmful, feasible=feasible, maximum=maximum,
                baseline=floor, spent=learned["spent"], blocked=learned["blocked"])


def generate(family, sequence, shard, output, smoke):
    seal = lock()
    if family not in FAMILIES or sequence not in SEQUENCES or not 0 <= shard < SHARDS:
        raise ValueError("the repeated-edit case is outside its registered cohort")
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{family}-{sequence}-{shard}.jsonl.gz"
    with compressed_records(path) as write:
        for draw in draws:
            write(case(family, sequence, draw))
    write_json(path.with_suffix(".json"), dict(lock=seal, sha256=file_hash(path), rows=len(draws)))


def validate(row, family, sequence, draw):
    _, first, second, cutoff, at_first, at_second = schedule(family, draw, NAMESPACE)
    expected = (first, second, cutoff, at_first, at_second, family, sequence, draw, TOTAL, 0)
    fields = ("first", "second", "cutoff", "first_sample", "second_sample", "family", "sequence", "draw", "spent", "blocked")
    floor = design.FAMILIES[family].baseline
    if tuple(row[key] for key in fields) != expected or not floor == row["baseline"] <= row["feasible"] <= row["maximum"] <= 1:
        raise ValueError("the repeated edit row deviates from its registered schedule or payout range")
    for point, active in (("first_value", "first_active"), ("sampled", "sampled_active"), ("final", "final_active")):
        if not floor <= row[point] <= 1 or not row[active] and row[point] != floor:
            raise ValueError("a repeated-edit assessment used a policy outside a live release")
    for events, start, end in ((row["first_phase"], first, second), (row["second_phase"], second, cutoff + 1)):
        if any(not start <= time < end for time in events.values() if time is not None):
            raise ValueError("a mechanism was recorded outside its registered phase")
        alarm, repair, proof, repair_proof = (events[key] for key in ("alarm", "repair", "proof", "repair_proof"))
        if (repair is not None and (alarm is None or alarm > repair) or
                repair_proof is not None and (repair is None or proof is None or max(proof, repair) > repair_proof)):
            raise ValueError("repair or recertification occurred before its recorded prerequisite")
        for event in ("transport_update", "transport_renewal"):
            if events[event] is not None and (events["transport_start"] is None or events["transport_start"] > events[event]):
                raise ValueError("a checked response was released before its transport attempt")


def summarize(directory, output):
    seal = lock()
    rows = {(family, sequence): [] for family in FAMILIES for sequence in SEQUENCES}
    receipts, seen = [], set()
    for path in sorted(directory.rglob("*.jsonl.gz")):
        family, sequence, label = path.name.removesuffix(".jsonl.gz").rsplit("-", 2)
        shard = int(label)
        key = family, sequence
        if key not in rows or not 0 <= shard < SHARDS or (*key, shard) in seen:
            raise ValueError("the repeated-edit report contains a duplicate or unregistered shard")
        seen.add((*key, shard))
        receipt, items = verified_shard(path, seal)
        receipts.append(dict(family=family, sequence=sequence, shard=shard, **receipt))
        expected, observed = set(DRAWS[shard::SHARDS]), set()
        for row in items:
            draw = row["draw"]
            if draw in observed or draw not in expected:
                raise ValueError("a repeated-edit draw is outside its registered cohort")
            validate(row, family, sequence, draw)
            rows[key].append(row)
            observed.add(draw)
        if observed != expected:
            raise ValueError("a repeated-edit shard is incomplete")
    if len(seen) != SHARDS * len(rows):
        raise ValueError("the complete repeated-edit report is still missing shards")
    cells = []
    for group in rows.values():
        result = aggregate(sorted(group, key=lambda row: row["draw"]), len(rows))
        for point in ("first", "sampled", "final"):
            result[f"response_{point}"] = sum(row[f"{point}_kind"] == KEY for row in group)
        for point in ("first", "second"):
            for event in ("response_signal", "transport_start", "transport_update", "transport_renewal"):
                result[f"{point}_{event}"] = sum(row[f"{point}_phase"][event] is not None for row in group)
        cells.append(result)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "source-receipts.csv", receipts)
    joint = {f"joint_{target}": sum(c["harm_pass"] and c[f"sampled_pass_{target}"] and c[f"final_pass_{target}"] for c in cells)
             for target in (80, 90)}
    write_json(output / "verdict.json", dict(cells=len(cells), passed=joint["joint_80"] == len(cells), **joint))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    jobs = commands.add_parser("generate")
    jobs.add_argument("--family", choices=FAMILIES, required=True)
    jobs.add_argument("--sequence", choices=SEQUENCES, required=True)
    jobs.add_argument("--shard", type=int, required=True)
    jobs.add_argument("--output", type=Path, required=True)
    jobs.add_argument("--smoke", action="store_true")
    summary = commands.add_parser("summarize")
    summary.add_argument("--input", type=Path, dest="directory", required=True)
    summary.add_argument("--output", type=Path, required=True)
    options = vars(parser.parse_args())
    operation = options.pop("command")
    if operation == "matrix":
        print(json.dumps(matrix()))
    elif operation == "generate":
        generate(**options)
    else:
        summarize(**options)

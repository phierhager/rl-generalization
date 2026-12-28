"""Regenerate frozen transport draws with compatible repair diagnostics."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import continual_evaluation, transport_response_panel as design
from wide_transfer.certified_feedback_switch_study import generate as original_generate
from wide_transfer.study import stage
from wide_transfer.verify import ROOT


REQUEST = ROOT / "wide_transfer" / "transport-response-recovery-request.json"
SOURCE_RUN = 47997737275


def repair_stage(cycle, value, regime):
    if cycle is None or not cycle.get("response_transport"):
        return stage(cycle, value, regime)
    selected = cycle["selected"]
    if selected == "unchecked_transport":
        if cycle["proof"]["bound"] != 0 or cycle["bank"] != {"incumbent": cycle["policy"]}:
            raise ValueError("an unchecked response cycle must reference its retired incumbent")
        selected = "incumbent"
    if cycle["bank"][selected] != cycle["policy"]:
        raise ValueError("the response record and its selected bank entry disagree")
    # The legacy diagnostic counts reward discoveries and retained trials from a search fit.
    # A response-transport cycle uses new response probes and supplies no such counts or forecast.
    measured = dict(cycle, selected=selected, goals=0 if cycle["goals"] is None else cycle["goals"],
                    retained=cycle.get("retained", 0), forecast=cycle.get("forecast"))
    return stage(measured, value, regime)


def matrix():
    request = read_json(REQUEST)
    if request["source_run"] != SOURCE_RUN or request["lock"] != design.lock():
        raise ValueError("the recovery request changed the registered source")
    jobs = []
    for item in request["shards"]:
        family, shard = item["family"], item["shard"]
        if (family not in design.FAMILIES or not design.FAMILIES[family].qualified or type(shard) is not int
                or not 0 <= shard < design.SHARDS[family] or type(item["job"]) is not int or item["job"] < 1):
            raise ValueError("the recovery request must name an original failed qualification shard")
        jobs.append(dict(family=family, shard=shard))
    if not jobs or len({(job["family"], job["shard"]) for job in jobs}) != len(jobs):
        raise ValueError("at least one unique original shard is required")
    return dict(include=jobs)


def recover(family, shard, output):
    # Scope the post-run diagnostic adapter to this recovery process.
    with patch.object(continual_evaluation, "stage", repair_stage):
        original_generate(design, family, shard, output, smoke=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("matrix")
    worker = commands.add_parser("recover")
    worker.add_argument("--family", required=True)
    worker.add_argument("--shard", required=True, type=int)
    worker.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = matrix()
    if args.command == "matrix":
        print(json.dumps(plan))
    elif dict(family=args.family, shard=args.shard) in plan["include"]:
        recover(args.family, args.shard, args.output)
    else:
        raise ValueError("the requested shard is not in the recovery registration")

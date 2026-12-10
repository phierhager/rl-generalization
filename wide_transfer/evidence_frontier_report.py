"""Compile the registered qualification and scope each timing report to its family."""

import argparse
from collections import defaultdict
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from wide_transfer import evidence_frontier_panel as design
from wide_transfer import recovery_stage_budget
from wide_transfer.transport_response_report import report


def compile_report(source, output, registration=design.__name__, panel="evidence_frontier"):
    protocol = import_module(registration)
    registered = {f"{family}-{shard}.jsonl.gz": family
                  for family, count in protocol.SHARDS.items() for shard in range(count)}
    paths = list(source.rglob("*.jsonl.gz"))
    if len(paths) != len(registered) or {path.name for path in paths} != registered.keys():
        raise ValueError("the report requires exactly one copy of every registered shard")
    families = defaultdict(list)
    for path in paths:
        families[registered[path.name]].append(path.resolve())

    report(protocol, source, output, family=None)
    with TemporaryDirectory(prefix="evidence-frontier-timing-") as workspace:
        with patch.dict(recovery_stage_budget.PANELS, {panel: protocol.__name__}):
            for family in protocol.WITNESSES:
                directory = Path(workspace, family)
                directory.mkdir()
                for data in families[family]:
                    receipt = data.with_suffix(".json")
                    (directory / data.name).symlink_to(data)
                    (directory / receipt.name).symlink_to(receipt)
                recovery_stage_budget.report(panel, family, directory,
                                             output / "recovery-stages" / family)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--registration", default=design.__name__)
    parser.add_argument("--panel", default="evidence_frontier")
    compile_report(**vars(parser.parse_args()))

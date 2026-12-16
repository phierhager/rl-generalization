"""Stage verified transport recovery artifacts with the original cohort."""

from shutil import copy2
from subprocess import run

from confirmatory.study import file_hash
from wide_transfer import transport_response_panel as design
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.transport_response_shard_recovery import SOURCE_RUN


def registered(contract):
    source = contract.get("source_run", contract.get("workflow_run"))
    if source != SOURCE_RUN or contract["lock"] != design.lock() or not contract["recoveries"]:
        raise ValueError("a recovered report requires the original transport qualification and its recovery artifacts")
    requested = {}
    for entry in contract["recoveries"]:
        workflow = entry["workflow_run"]
        if type(workflow) is not int or workflow < 1 or not entry["shards"]:
            raise ValueError("each recovery needs a workflow and at least one shard")
        for item in entry["shards"]:
            family, shard = item["family"], item["shard"]
            identity = family, shard
            if (family not in design.FAMILIES or not design.FAMILIES[family].qualified or type(shard) is not int
                    or not 0 <= shard < design.SHARDS[family] or identity in requested):
                raise ValueError("recovered shards must belong to unique original qualification partitions")
            requested[identity] = workflow
    return requested


def stage_sources(contract, original, staging, family=None):
    requested = registered(contract)
    seal = design.lock()
    for (key, shard), workflow in requested.items():
        if family is not None and key != family:
            continue
        name = f"{key}-{shard}"
        label = f"transport-response-recovered-shard-{name}"
        folder = staging / str(workflow) / name
        run(["gh", "run", "download", str(workflow), "--name", label, "--dir", str(folder)], check=True)
        restored = folder / f"{name}.jsonl.gz"
        if set(path.name for path in folder.iterdir()) != {restored.name, restored.with_suffix(".json").name}:
            raise ValueError("the recovery artifact differs from its registered partition")
        verified_shard(restored, seal)
        older = list(original.rglob(restored.name))
        if older:
            earlier, = older
            if (file_hash(earlier) != file_hash(restored)
                    or earlier.with_suffix(".json").read_bytes() != restored.with_suffix(".json").read_bytes()):
                raise ValueError("two artifacts disagree on an original transport shard")
            continue
        dest = original / label
        dest.mkdir(parents=True, exist_ok=True)
        for path in (restored, restored.with_suffix(".json")):
            copy2(path, dest / path.name)

"""Stage signed qualification shards with paced GitHub artifact requests."""

import argparse
from hashlib import sha256
import json
from os import environ
from pathlib import Path
from subprocess import PIPE, run
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZipFile

from wide_transfer import evidence_frontier_panel as design


SHARD_PREFIX = "evidence-frontier-panel-shard-"
RETRY_DELAYS = (15, 30, 60, 60)


def download(endpoint, destination, artifact):
    for delay in (*RETRY_DELAYS, None):
        with destination.open("wb") as received:
            result = run(("gh", "api", endpoint), stdout=received, stderr=PIPE, check=False, text=True)
        if result.returncode == 0:
            return
        reason = result.stderr.lower()
        if delay is None or ("rate limit" not in reason and "http 429" not in reason):
            raise ValueError(f"artifact download failed for {artifact}: {result.stderr.strip()}")
        print(f"GitHub throttled {artifact}. Retrying in {delay} seconds.", flush=True)
        sleep(delay)


def stage(run_id, output):
    api = f"repos/{environ['GITHUB_REPOSITORY']}/actions"
    listing = run(("gh", "api", "--paginate", "--slurp", f"{api}/runs/{run_id}/artifacts?per_page=100"),
                  stdout=PIPE, check=True, text=True)
    artifacts = [item for page in json.loads(listing.stdout) for item in page["artifacts"]
                 if item["name"].startswith(SHARD_PREFIX) and not item["expired"]]
    registered = {f"{SHARD_PREFIX}{family}-{part}" for family, count in design.SHARDS.items() for part in range(count)}
    if len(artifacts) != len(registered) or {item["name"] for item in artifacts} != registered:
        raise ValueError("the workflow needs all original registered qualification artifacts")

    with TemporaryDirectory(prefix="evidence-frontier-download-") as workspace:
        archive = Path(workspace) / "artifact.zip"
        for index, item in enumerate(sorted(artifacts, key=lambda artifact: artifact["name"]), start=1):
            name = item["name"]
            download(f"{api}/artifacts/{item['id']}/zip", archive, name)
            with archive.open("rb") as reader:
                digest = sha256()
                for chunk in iter(lambda: reader.read(1024 * 1024), b""):
                    digest.update(chunk)
            if archive.stat().st_size != item["size_in_bytes"] or "sha256:" + digest.hexdigest() != item["digest"]:
                raise ValueError(f"the artifact bytes changed for {name}")
            destination = output / name
            destination.mkdir(parents=True, exist_ok=True)
            stem = name.removeprefix(SHARD_PREFIX) + ".jsonl"
            expected = {stem + ".gz", stem + ".json"}
            with ZipFile(archive) as package:
                if len(package.namelist()) != len(expected) or set(package.namelist()) != expected:
                    raise ValueError(f"unexpected files in {name}")
                for file in expected:
                    (destination / file).write_bytes(package.read(file))
            if index % 25 == 0 or index == len(artifacts):
                print(f"Verified {index} of {len(artifacts)} original archives", flush=True)
            if index < len(artifacts):
                sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    stage(**vars(parser.parse_args()))

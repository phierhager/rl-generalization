"""Verify the live learner and evaluation seal before selecting new tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_replanning import verify_replanning


def verify_live_response():
    verify_replanning()
    manifest = ROOT / "wide_transfer" / "live-response-learner-lock.json"
    sources = read_json(manifest)["sources"]
    for path, digest in sources.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"live learner or assessment source changed: {path}")
    return len(sources)


if __name__ == "__main__":
    print(f"Verified {verify_live_response()} live response sources and the predecessor seal.")

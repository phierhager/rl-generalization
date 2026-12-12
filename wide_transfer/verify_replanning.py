"""Verify the learner and evaluation freeze before selecting external tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_archive import verify_archive


def verify_replanning():
    verify_archive()
    manifest = ROOT / "wide_transfer" / "replanning-learner-lock.json"
    sources = read_json(manifest)["sources"]
    for path, digest in sources.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"replanning learner or assessment source changed: {path}")
    return len(sources)


if __name__ == "__main__":
    print(f"Verified {verify_replanning()} replanning sources and the complete archive learner seal.")

"""Verify the availability learner and evaluation before family selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_certified_feedback import verify_certified_feedback


def verify_available_feedback():
    verify_certified_feedback()
    sources = read_json(ROOT / "wide_transfer" / "available-feedback-learner-lock.json")["sources"]
    for path, digest in sources.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"available feedback source changed: {path}")
    return len(sources)


if __name__ == "__main__":
    print(f"Verified {verify_available_feedback()} availability sources and the predecessor seal.")

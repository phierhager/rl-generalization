"""Verify the feedback source freeze before any new family inspection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_live_response import verify_live_response


def verify_certified_feedback():
    verify_live_response()
    sources = read_json(ROOT / "wide_transfer" / "certified-feedback-learner-lock.json")["sources"]
    for path, digest in sources.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"certified feedback source changed: {path}")
    return len(sources)


if __name__ == "__main__":
    print(f"Verified {verify_certified_feedback()} certified feedback sources and the predecessor seal.")

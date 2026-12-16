"""Verify the eighth-cycle learner and assessment before adapter selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_structured import verify_structured


LOCK = ROOT / "wide_transfer" / "repeated-action-learner-lock.json"


def verify_repeated_action():
    frozen = verify_structured()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"repeated-action learner or evaluation source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_repeated_action())} learner and assessment sources for cycle eight.")

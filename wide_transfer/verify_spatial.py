"""Verify the ninth-cycle learner and scoring rules before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_repeated_action import verify_repeated_action


LOCK = ROOT / "wide_transfer" / "spatial-learner-lock.json"


def verify_spatial():
    frozen = verify_repeated_action()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"spatial learner or evaluation source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_spatial())} learner and assessment sources for cycle nine.")

"""Verify the seventh-cycle learner and assessment before adapter selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_continual import verify_continual


LOCK = ROOT / "wide_transfer" / "structured-learner-lock.json"


def verify_structured():
    frozen = verify_continual()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"structured learner or evaluation source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_structured())} learner and assessment sources for cycle seven.")

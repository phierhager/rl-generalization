"""Verify the sixth-cycle fixed learner and evaluation sources."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_transport import verify_transport


LOCK = ROOT / "wide_transfer" / "continual-learner-lock.json"


def verify_continual():
    frozen = verify_transport()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"continual learner or evaluation source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_continual())} learner and assessment sources for cycle six.")

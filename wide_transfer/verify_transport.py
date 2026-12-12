"""Verify the fifth-cycle learner source seal."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_envelope import verify_envelope


LOCK = ROOT / "wide_transfer" / "transport-learner-lock.json"


def verify_transport():
    frozen = verify_envelope()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"transport learner source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_transport())} learner sources for cycle five.")

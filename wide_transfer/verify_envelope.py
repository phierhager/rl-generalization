"""Verify the fourth-cycle source seal."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_typed import verify_typed


LOCK = ROOT / "wide_transfer" / "envelope-learner-lock.json"


def verify_envelope():
    frozen = verify_typed()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"outcome envelope learner source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_envelope())} learner sources for cycle four.")

"""Verify the third-cycle learner and its transitive frozen dependencies."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_evidence_budget import verify_evidence_budget


LOCK = ROOT / "wide_transfer" / "typed-learner-lock.json"


def verify_typed():
    frozen = verify_evidence_budget()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"typed learner source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_typed())} learner sources for cycle three.")

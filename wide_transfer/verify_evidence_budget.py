"""Verify the second external cycle before reading new-family evidence."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT, verify


LOCK = ROOT / "wide_transfer" / "evidence-budget-lock.json"


def verify_evidence_budget():
    frozen = verify()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"second-cycle learner source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_evidence_budget())} learner sources for cycle two.")

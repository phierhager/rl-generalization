"""Verify the checked evidence archive and assessment before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_stochastic import verify_stochastic


LOCK = ROOT / "wide_transfer" / "archive-learner-lock.json"


def verify_archive():
    frozen = verify_stochastic()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"archive learner or assessment source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_archive())} learner and assessment sources for cycle eleven.")

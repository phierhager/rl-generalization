"""Verify stochastic response learning and auditing before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_spatial import verify_spatial


LOCK = ROOT / "wide_transfer" / "stochastic-learner-lock.json"


def verify_stochastic():
    frozen = verify_spatial()
    extra = read_json(LOCK)["sources"]
    for path, digest in extra.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"stochastic learner or evaluation source changed: {path}")
    return {**frozen, **extra}


if __name__ == "__main__":
    print(f"Verified {len(verify_stochastic())} learner and assessment sources for cycle ten.")

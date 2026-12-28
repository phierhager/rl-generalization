"""Check the source and evaluation seal before inspecting the next task families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_available_feedback import verify_available_feedback


def verify_partial_repair():
    verify_available_feedback()
    sealed = read_json(ROOT / "wide_transfer" / "partial-repair-learner-lock.json")["sources"]
    for path, digest in sealed.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"partial repair source changed: {path}")
    return len(sealed)


if __name__ == "__main__":
    print(f"Verified {verify_partial_repair()} partial repair sources and the predecessor seal.")

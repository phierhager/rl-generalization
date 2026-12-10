"""Seal the proposed challenge intervention before external task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_guarded import verify as verify_previous


SOURCES = (
    ".github/workflows/wide-transfer-repair-stress-freeze.yml",
    "WIDE_TRANSFER_REPAIR_STRESS_FREEZE.md",
    "wide_transfer/repair_stress.py",
    "wide_transfer/repair_stress_evaluation.py",
    "wide_transfer/repair_stress_study.py",
    "wide_transfer/repair_stress_transfer.py",
    "wide_transfer/tests/test_repair_stress.py",
    "wide_transfer/verify_repair_stress.py",
)
MANIFEST = ROOT / "wide_transfer" / "repair-stress-learner-lock.json"


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the protected challenge options or evaluation changed after freezing")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

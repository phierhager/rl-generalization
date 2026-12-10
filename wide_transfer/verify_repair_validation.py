"""Seal the challenge-validation decision before new environment selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_repair_stress import verify as verify_previous


SOURCES = (
    ".github/workflows/wide-transfer-repair-validation-freeze.yml",
    "WIDE_TRANSFER_REPAIR_VALIDATION_FREEZE.md",
    "wide_transfer/challenge_assay.py",
    "wide_transfer/repair_challenge_validation.py",
    "wide_transfer/repair_validation_evaluation.py",
    "wide_transfer/repair_validation_study.py",
    "wide_transfer/repair_validation_transfer.py",
    "wide_transfer/tests/test_challenge_assay.py",
    "wide_transfer/tests/test_repair_validation.py",
    "wide_transfer/verify_repair_validation.py",
)
MANIFEST = ROOT / "wide_transfer" / "repair-validation-learner-lock.json"


def manifest():
    return dict(preceding=verify_previous(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the positive-control rule or prospective evaluation changed after freezing")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

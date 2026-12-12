"""Seal candidate retention, repair screening, and fresh evidence requirements."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_relative_monitor import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-bank-repair-freeze.yml",
    "WIDE_TRANSFER_BANK_REPAIR_FREEZE.md",
    "wide_transfer/bank_repair_evaluation.py",
    "wide_transfer/bank_repair_study.py",
    "wide_transfer/bank_repair_transfer.py",
    "wide_transfer/repair_bank.py",
    "wide_transfer/tests/test_bank_repair_transfer.py",
    "wide_transfer/verify_bank_repair.py",
)
MANIFEST = ROOT / "wide_transfer" / "bank-repair-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the repair bank or the prospective acceptance rules changed")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

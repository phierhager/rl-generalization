"""Seal the guard, learner, and evaluation before new task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_stream_bank import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-guarded-freeze.yml",
    "WIDE_TRANSFER_GUARDED_FREEZE.md",
    "wide_transfer/decision_guard.py",
    "wide_transfer/guarded_evaluation.py",
    "wide_transfer/guarded_study.py",
    "wide_transfer/guarded_transfer.py",
    "wide_transfer/tests/test_decision_guard.py",
    "wide_transfer/verify_guarded.py",
)
MANIFEST = ROOT / "wide_transfer" / "guarded-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the repeated decision evidence or prospective evaluation changed after freezing")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

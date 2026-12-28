"""Verify that the feedback and fixed-command comparison precedes task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_hazard_screen_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-observed-decision-freeze.yml",
    "WIDE_TRANSFER_OBSERVED_DECISION_FREEZE.md",
    "wide_transfer/observed_decision_evaluation.py",
    "wide_transfer/observed_decision_study.py",
    "wide_transfer/observed_decision_transfer.py",
    "wide_transfer/tests/test_observed_decision_transfer.py",
    "wide_transfer/verify_observed_decision_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "observed-decision-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the observed feedback comparison differs from its preselection seal")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

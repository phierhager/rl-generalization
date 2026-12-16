"""Seal the structural portfolio before registering fresh environment families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_relative_feedback import verify as verify_previous


SOURCES = (
    ".github/workflows/wide-transfer-structural-portfolio-freeze.yml",
    "WIDE_TRANSFER_STRUCTURAL_PORTFOLIO_FREEZE.md",
    "wide_transfer/assignment_portfolio_development.py",
    "wide_transfer/assignment_recertification_development.py",
    "wide_transfer/assignment_repair_development.py",
    "wide_transfer/assignment_structure_development.py",
    "wide_transfer/relative-feedback-native-requirements.txt",
    "wide_transfer/stateful_assignment_evidence_development.py",
    "wide_transfer/structural_portfolio_evaluation.py",
    "wide_transfer/structural_portfolio_freeze.py",
    "wide_transfer/structural_portfolio_learner.py",
    "wide_transfer/verify_structural_portfolio.py",
)
MANIFEST = ROOT / "wide_transfer" / "structural-portfolio-learner-lock.json"


def manifest():
    return dict(previous=verify_previous(), sources={source: file_hash(ROOT / source) for source in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the structural portfolio freeze has a missing or changed source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

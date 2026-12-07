"""Verify the relative feedback learner before choosing new task families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_checked_command import verify_checked_command


SOURCES = (
    ".github/workflows/wide-transfer-relative-feedback-freeze.yml",
    "WIDE_TRANSFER_RELATIVE_FEEDBACK_FREEZE.md",
    "wide_transfer/certified_feedback_switch_evaluation.py",
    "wide_transfer/certified_feedback_switch_loop.py",
    "wide_transfer/certified_feedback_switch_study.py",
    "wide_transfer/checked-command-requirements.txt",
    "wide_transfer/decision_switch_audit.py",
    "wide_transfer/equilibrium_feedback_development.py",
    "wide_transfer/equilibrium_feedback_loop.py",
    "wide_transfer/equilibrium_recalibration_development.py",
    "wide_transfer/oracle_bracket.py",
    "wide_transfer/verify_relative_feedback.py",
)


def verify():
    previous = verify_checked_command()
    manifest = ROOT / "wide_transfer" / "relative-feedback-learner-lock.json"
    record = read_json(manifest)
    expected = {path: file_hash(ROOT / path) for path in SOURCES}
    if record != dict(previous=previous, sources=expected):
        raise ValueError("the relative feedback freeze has a missing or modified source")
    return file_hash(manifest)


if __name__ == "__main__":
    print(verify())

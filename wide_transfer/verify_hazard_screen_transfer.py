"""Verify the paired selectors, the inherited audit, and the external criteria."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_triggered_audit_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-hazard-screen-freeze.yml",
    "WIDE_TRANSFER_HAZARD_SCREEN_FREEZE.md",
    "wide_transfer/hazard_screen_evaluation.py",
    "wide_transfer/hazard_screen_study.py",
    "wide_transfer/hazard_screen_transfer.py",
    "wide_transfer/tests/test_hazard_screen_transfer.py",
    "wide_transfer/triggered_audit_study.py",
    "wide_transfer/verify_hazard_screen_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "hazard-screen-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the scouting comparison or external acceptance rules differ from the freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

"""Freeze the checked progress learner and assessment before selecting its task families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.progress_reuse_development import lock as repair_registration
from wide_transfer.verify import ROOT
from wide_transfer.verify_evidence_frontier import verify as prior_evaluation


SOURCES = (
    ".github/workflows/wide-transfer-checked-progress-freeze.yml",
    "WIDE_TRANSFER_CHECKED_PROGRESS_FREEZE.md",
    "confirmatory/requirements-core.txt",
    "wide_transfer/checked_progress_evaluation.py",
    "wide_transfer/checked_progress_live.py",
    "wide_transfer/recorded_progress.py",
    "wide_transfer/verify_checked_progress.py",
)
MANIFEST = ROOT / "wide_transfer" / "checked-progress-learner-lock.json"


def manifest():
    return dict(preceding=prior_evaluation(), development=repair_registration(),
                sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the checked progress learner or evaluation rules differ from the preselection seal")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

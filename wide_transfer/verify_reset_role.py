"""Seal the unchanged controller, allocation schedules, and operational outcomes."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_localized_repair_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-reset-role-freeze.yml",
    "WIDE_TRANSFER_RESET_ROLE_FREEZE.md",
    "wide_transfer/predictable_roles.py",
    "wide_transfer/reset_role_evaluation.py",
    "wide_transfer/reset_role_schedule.py",
    "wide_transfer/reset_role_study.py",
    "wide_transfer/tests/test_predictable_roles.py",
    "wide_transfer/tests/test_reset_role_schedule.py",
    "wide_transfer/verify_reset_role.py",
)
MANIFEST = ROOT / "wide_transfer" / "reset-role-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the reset role learner or the acceptance criteria differ from the freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

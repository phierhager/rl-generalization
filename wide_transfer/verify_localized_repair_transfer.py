"""Seal localized repair, independent evidence, and the operational harm estimand."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_monitored_composition_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-localized-repair-freeze.yml",
    "WIDE_TRANSFER_LOCALIZED_REPAIR_FREEZE.md",
    "wide_transfer/localized_repair_evaluation.py",
    "wide_transfer/localized_repair_study.py",
    "wide_transfer/localized_repair_transfer.py",
    "wide_transfer/role_averaged_harm.py",
    "wide_transfer/tests/test_compose_decisions_transfer.py",
    "wide_transfer/tests/test_localized_repair_transfer.py",
    "wide_transfer/tests/test_role_averaged_harm.py",
    "wide_transfer/verify_localized_repair_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "localized-repair-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("localized repair or the acceptance criteria differ from the freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

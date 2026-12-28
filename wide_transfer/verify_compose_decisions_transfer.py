"""Verify the frozen composition of the preceding public feedback rules."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_observed_decision_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-compose-decisions-freeze.yml",
    "WIDE_TRANSFER_COMPOSE_DECISIONS_FREEZE.md",
    "wide_transfer/compose_decisions_evaluation.py",
    "wide_transfer/compose_decisions_study.py",
    "wide_transfer/compose_decisions_transfer.py",
    "wide_transfer/tests/test_compose_decisions_transfer.py",
    "wide_transfer/verify_compose_decisions_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "compose-decisions-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the composition pipeline or external criteria differ from the frozen specification")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

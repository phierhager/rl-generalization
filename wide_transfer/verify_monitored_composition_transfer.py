"""Seal blind monitoring and repair before selecting its external environments."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_composition_backoff_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-monitored-composition-freeze.yml",
    "WIDE_TRANSFER_MONITORED_COMPOSITION_FREEZE.md",
    "wide_transfer/monitored_composition_evaluation.py",
    "wide_transfer/monitored_composition_study.py",
    "wide_transfer/monitored_composition_transfer.py",
    "wide_transfer/tests/test_monitored_composition_transfer.py",
    "wide_transfer/verify_monitored_composition_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "monitored-composition-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("blind monitoring or its acceptance rules differ from the freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

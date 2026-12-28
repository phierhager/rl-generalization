"""Seal the learner, comparison and gates before selecting either tasks or draws."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_checked_progress import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-partial-transport-freeze.yml",
    "WIDE_TRANSFER_PARTIAL_TRANSPORT_FREEZE.md",
    "wide_transfer/partial_transport_evaluation.py",
    "wide_transfer/partial_transport_live.py",
    "wide_transfer/partial_transport_policy.py",
    "wide_transfer/tests/test_partial_transport.py",
    "wide_transfer/verify_partial_transport.py",
)
MANIFEST = ROOT / "wide_transfer" / "partial-transport-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the partial response learner or evaluation differs from its preselection seal")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

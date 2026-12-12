"""Seal the comparative evidence streams, repair, and powered assessment."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_bank_repair import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-stream-bank-freeze.yml",
    "WIDE_TRANSFER_STREAM_BANK_FREEZE.md",
    "wide_transfer/stream_advantage.py",
    "wide_transfer/stream_bank_evaluation.py",
    "wide_transfer/stream_bank_study.py",
    "wide_transfer/stream_bank_transfer.py",
    "wide_transfer/tests/test_stream_advantage.py",
    "wide_transfer/tests/test_stream_bank_transfer.py",
    "wide_transfer/verify_stream_bank.py",
)
MANIFEST = ROOT / "wide_transfer" / "stream-bank-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the streaming evidence and acceptance rules do not match the freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

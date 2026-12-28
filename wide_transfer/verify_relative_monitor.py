"""Seal the gain-relative monitor before examining external families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_reset_role import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-relative-monitor-freeze.yml",
    "WIDE_TRANSFER_RELATIVE_MONITOR_FREEZE.md",
    "wide_transfer/relative_monitor_evaluation.py",
    "wide_transfer/relative_monitor_study.py",
    "wide_transfer/relative_monitor_transfer.py",
    "wide_transfer/tests/test_relative_monitor_transfer.py",
    "wide_transfer/verify_relative_monitor.py",
)
MANIFEST = ROOT / "wide_transfer" / "relative-monitor-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("comparative monitoring differs from its preselection freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

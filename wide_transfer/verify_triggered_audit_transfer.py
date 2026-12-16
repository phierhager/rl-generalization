"""Seal candidate selection, the audit comparison, and its acceptance rules."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_partial_transport import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-triggered-audit-freeze.yml",
    "WIDE_TRANSFER_TRIGGERED_AUDIT_FREEZE.md",
    "confirmatory/requirements-core.txt",
    "wide_transfer/fixed_disagreement_audit.py",
    "wide_transfer/offline_displacement.py",
    "wide_transfer/paired_trajectory_certificate.py",
    "wide_transfer/triggered_audit_transfer.py",
    "wide_transfer/triggered_audit_evaluation.py",
    "wide_transfer/tests/test_triggered_audit_transfer.py",
    "wide_transfer/tests/test_fixed_disagreement_audit.py",
    "wide_transfer/tests/test_offline_displacement.py",
    "wide_transfer/verify_triggered_audit_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "triggered-audit-learner-lock.json"


def manifest():
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the fixed disagreement audit or its gates differ from the preselection seal")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

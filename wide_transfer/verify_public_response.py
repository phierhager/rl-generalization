"""Verify the public-response learner without importing a new task registry."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_adaptive_structure import verify as verify_structure


SOURCES = (
    ".github/workflows/wide-transfer-public-response-development.yml",
    ".github/workflows/wide-transfer-public-response-freeze.yml",
    "WIDE_TRANSFER_PUBLIC_RESPONSE_FREEZE.md",
    "wide_transfer/action_geometry_development.py",
    "wide_transfer/history_span_feedback_development.py",
    "wide_transfer/local_dynamics_geometry_development.py",
    "wide_transfer/public_feedback_windows_development.py",
    "wide_transfer/public_readout_development.py",
    "wide_transfer/public_response_comparison.py",
    "wide_transfer/public_response_development.py",
    "wide_transfer/public_response_evaluation.py",
    "wide_transfer/public_response_fit.py",
    "wide_transfer/public_response_learner.py",
    "wide_transfer/public_response_policy.py",
    "wide_transfer/span_checked_feedback_development.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
    "wide_transfer/verify_public_response.py",
)
MANIFEST = ROOT / "wide_transfer" / "public-response-learner-lock.json"


def manifest():
    return dict(previous=verify_structure(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the public-response freeze has a missing or changed source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

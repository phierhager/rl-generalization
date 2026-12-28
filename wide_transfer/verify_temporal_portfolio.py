"""Verify the temporal portfolio seal before registering a new family."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_structural_portfolio import verify as verify_structural


SOURCES = (
    ".github/workflows/wide-transfer-temporal-portfolio-freeze.yml",
    "WIDE_TRANSFER_TEMPORAL_PORTFOLIO_FREEZE.md",
    "wide_transfer/action_geometry_development.py",
    "wide_transfer/direct_feedback_development.py",
    "wide_transfer/history_span_feedback_development.py",
    "wide_transfer/local_dynamics_geometry_development.py",
    "wide_transfer/reused_feedback_probes_development.py",
    "wide_transfer/span_checked_feedback_development.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
    "wide_transfer/temporal_portfolio_evaluation.py",
    "wide_transfer/temporal_portfolio_freeze.py",
    "wide_transfer/temporal_portfolio_learner.py",
    "wide_transfer/verify_temporal_portfolio.py",
)
MANIFEST = ROOT / "wide_transfer" / "temporal-portfolio-learner-lock.json"


def manifest():
    return dict(previous=verify_structural(), sources={source: file_hash(ROOT / source) for source in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the temporal portfolio freeze has a missing or changed source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

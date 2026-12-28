"""Verify the completion portfolio freeze before new task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_motion_portfolio import verify as verify_motion


SOURCES = (
    ".github/workflows/wide-transfer-completion-portfolio-freeze.yml",
    "WIDE_TRANSFER_COMPLETION_PORTFOLIO_FREEZE.md",
    "wide_transfer/completion_belief.py",
    "wide_transfer/completion_live_fit.py",
    "wide_transfer/completion_portfolio_evaluation.py",
    "wide_transfer/completion_portfolio_freeze.py",
    "wide_transfer/completion_portfolio_learner.py",
    "wide_transfer/completion_structure.py",
    "wide_transfer/completion_structure_development.py",
    "wide_transfer/completion_transport_development.py",
    "wide_transfer/guarded_completion.py",
    "wide_transfer/incomplete_action_planning_development.py",
    "wide_transfer/neighbour_value_development.py",
    "wide_transfer/progress_discovery_development.py",
    "wide_transfer/verify_completion_portfolio.py",
)
MANIFEST = ROOT / "wide_transfer" / "completion-portfolio-learner-lock.json"


def manifest():
    return dict(previous=verify_motion(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the completion portfolio freeze has a missing or changed source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

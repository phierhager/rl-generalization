"""Verify the checked motion portfolio before selecting additional families."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_temporal_portfolio import verify as verify_temporal


SOURCES = (
    ".github/workflows/wide-transfer-motion-portfolio-freeze.yml",
    "WIDE_TRANSFER_MOTION_PORTFOLIO_FREEZE.md",
    "wide_transfer/conjunctive_exploration_development.py",
    "wide_transfer/learned_readout_memory_development.py",
    "wide_transfer/motion_portfolio_evaluation.py",
    "wide_transfer/motion_portfolio_freeze.py",
    "wide_transfer/motion_portfolio_learner.py",
    "wide_transfer/raster_effects.py",
    "wide_transfer/raster_effects_development.py",
    "wide_transfer/raster_repair_development.py",
    "wide_transfer/raster_transport.py",
    "wide_transfer/verify_motion_portfolio.py",
)
MANIFEST = ROOT / "wide_transfer" / "motion-portfolio-learner-lock.json"


def manifest():
    return dict(previous=verify_temporal(), sources={source: file_hash(ROOT / source) for source in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the checked motion portfolio freeze has a missing or changed source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

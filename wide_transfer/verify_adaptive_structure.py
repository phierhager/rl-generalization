"""Verify the adaptive structure learner independently of its next task registry."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_completion_portfolio import verify as verify_completion


SOURCES = (
    ".github/workflows/wide-transfer-adaptive-structure-freeze.yml",
    "WIDE_TRANSFER_ADAPTIVE_STRUCTURE_FREEZE.md",
    "wide_transfer/adaptive_structure_development.py",
    "wide_transfer/adaptive_structure_evaluation.py",
    "wide_transfer/adaptive_structure_freeze.py",
    "wide_transfer/adaptive_structure_learner.py",
    "wide_transfer/completion_early_repair_development.py",
    "wide_transfer/completion_live_goal_development.py",
    "wide_transfer/completion_objective_probes.py",
    "wide_transfer/completion_repeat_development.py",
    "wide_transfer/copied_effect_geometry.py",
    "wide_transfer/copied_effects_development.py",
    "wide_transfer/counter_structure_development.py",
    "wide_transfer/guarded_counter.py",
    "wide_transfer/guarded_writes.py",
    "wide_transfer/recorded_terminal_feedback.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
    "wide_transfer/terminal_feedback_development.py",
    "wide_transfer/verify_adaptive_structure.py",
)
MANIFEST = ROOT / "wide_transfer" / "adaptive-structure-learner-lock.json"


def manifest():
    return dict(previous=verify_completion(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the adaptive structure freeze has a missing or changed source")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

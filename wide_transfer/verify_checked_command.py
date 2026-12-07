"""Verify the checked command-value learner and its prospective evaluation seal."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_partial_repair import verify_partial_repair


SOURCES = (
    ".github/workflows/wide-transfer-checked-command-freeze.yml",
    "WIDE_TRANSFER_CHECKED_COMMAND_FREEZE.md",
    "wide_transfer/action_geometry_development.py",
    "wide_transfer/availability_composition_development.py",
    "wide_transfer/checked_command_evaluation.py",
    "wide_transfer/checked_command_loop.py",
    "wide_transfer/checked_command_online_development.py",
    "wide_transfer/checked_command_value.py",
    "wide_transfer/exploration_gate_development.py",
    "wide_transfer/held_command_value_development.py",
    "wide_transfer/paid_outcome_review.py",
    "wide_transfer/verify_checked_command.py",
)


def verify_checked_command():
    verify_partial_repair()
    manifest = ROOT / "wide_transfer" / "checked-command-learner-lock.json"
    sources = read_json(manifest)["sources"]
    if sources.keys() != set(SOURCES):
        raise ValueError("the checked command-value manifest does not list every frozen source")
    for path, digest in sources.items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"a sealed checked command-value source changed: {path}")
    return file_hash(manifest)


if __name__ == "__main__":
    print(verify_checked_command())

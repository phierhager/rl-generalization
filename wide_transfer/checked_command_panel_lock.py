"""Check the separate registration seal for the selected native tasks."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_checked_command import verify_checked_command


SOURCES = (
    ".github/workflows/wide-transfer-checked-command-panel.yml",
    "WIDE_TRANSFER_CHECKED_COMMAND_PANEL.md",
    "wide_transfer/checked-command-requirements.txt",
    "wide_transfer/checked_command_native_games.py",
    "wide_transfer/checked_command_native_lqr.py",
    "wide_transfer/checked_command_panel.py",
    "wide_transfer/checked_command_panel_lock.py",
    "wide_transfer/checked_command_study.py",
    "wide_transfer/checked_command_witness.py",
)


def lock():
    learner = verify_checked_command()
    manifest = ROOT / "wide_transfer" / "checked-command-panel-lock.json"
    data = read_json(manifest)
    if data["learner"] != learner:
        raise ValueError("the native task registration refers to a different learner seal")
    if data["sources"].keys() != set(SOURCES):
        raise ValueError("the checked command-value panel manifest is incomplete")
    for path, digest in data["sources"].items():
        if file_hash(ROOT / path) != digest:
            raise ValueError(f"a checked-command native registration source changed: {path}")
    return file_hash(manifest)

"""Seal stress-triggered backoff and the power-calibrated early audit."""

from confirmatory.study import file_hash, read_json
from wide_transfer.composition_backoff_transfer import MIN_AUDIT_EPISODES
from wide_transfer.verify import ROOT
from wide_transfer.verify_compose_decisions_transfer import verify as verify_predecessor


SOURCES = (
    ".github/workflows/wide-transfer-composition-backoff-freeze.yml",
    "WIDE_TRANSFER_COMPOSITION_BACKOFF_FREEZE.md",
    "wide_transfer/audit-checkpoint-power.json",
    "wide_transfer/audit_checkpoint_power.py",
    "wide_transfer/composition_backoff_evaluation.py",
    "wide_transfer/composition_backoff_study.py",
    "wide_transfer/composition_backoff_transfer.py",
    "wide_transfer/tests/test_compose_decisions_transfer.py",
    "wide_transfer/tests/test_composition_backoff_transfer.py",
    "wide_transfer/verify_composition_backoff_transfer.py",
)
MANIFEST = ROOT / "wide_transfer" / "composition-backoff-learner-lock.json"


def manifest():
    power = read_json(ROOT / "wide_transfer" / "audit-checkpoint-power.json")
    case = power["scenarios"][str(power["planning_exposure"])]
    if case["earliest_count_for_planning_power"] != MIN_AUDIT_EPISODES:
        raise ValueError("the early audit does not match the verified power calculation")
    return dict(preceding=verify_predecessor(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the stress alarm, independent audit, or acceptance rule differs from the freeze")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

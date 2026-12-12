"""Bind the new external challenge to the already sealed learner before task selection."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_transport_response import verify as verify_transport


SOURCES = (
    ".github/workflows/wide-transfer-evidence-frontier-freeze.yml",
    "WIDE_TRANSFER_EVIDENCE_FRONTIER_FREEZE.md",
    "wide_transfer/recovery_stage_budget.py",
    "wide_transfer/verify_evidence_frontier.py",
)
MANIFEST = ROOT / "wide_transfer" / "evidence-frontier-learner-lock.json"


def manifest():
    return dict(learner=verify_transport(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the external evaluation protocol or its learner has changed")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

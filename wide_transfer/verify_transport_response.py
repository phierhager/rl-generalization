"""Verify the response transport learner without a new task registration."""

from confirmatory.study import file_hash, read_json
from wide_transfer.verify import ROOT
from wide_transfer.verify_public_response import verify as verify_response


SOURCES = (
    ".github/workflows/wide-transfer-transport-response-development.yml",
    ".github/workflows/wide-transfer-transport-response-freeze.yml",
    "WIDE_TRANSFER_TRANSPORT_RESPONSE_FREEZE.md",
    "wide_transfer/public_response_alarm_development.py",
    "wide_transfer/response_live_development.py",
    "wide_transfer/response_transport_development.py",
    "wide_transfer/response_transport_live_development.py",
    "wide_transfer/sequential_ranks.py",
    "wide_transfer/structural-portfolio-native-requirements.txt",
    "wide_transfer/transport_response_comparison.py",
    "wide_transfer/transport_response_development.py",
    "wide_transfer/transport_response_evaluation.py",
    "wide_transfer/transport_response_learner.py",
    "wide_transfer/verify_transport_response.py",
)
MANIFEST = ROOT / "wide_transfer" / "transport-response-learner-lock.json"


def manifest():
    return dict(previous=verify_response(), sources={path: file_hash(ROOT / path) for path in SOURCES})


def verify():
    if read_json(MANIFEST) != manifest():
        raise ValueError("the response transport learner source is incomplete or changed")
    return file_hash(MANIFEST)


if __name__ == "__main__":
    print(verify())

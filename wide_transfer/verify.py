"""Check the registered learner and reused mechanisms against their source seal."""

import json
from pathlib import Path

from confirmatory.study import file_hash


ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "wide_transfer" / "learner-lock.json"


def verify():
    sources = json.loads(LOCK.read_text())["sources"]
    for name, expected in sources.items():
        if file_hash(ROOT / name) != expected:
            raise ValueError(f"frozen learner source changed: {name}")
    return sources


if __name__ == "__main__":
    print(f"Verified {len(verify())} frozen learner sources.")

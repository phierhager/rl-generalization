"""Check the integrated transport learner on disclosed numerical and refusal cases."""

import argparse
from itertools import product
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.public_response_development import DRAWS, FAMILIES, LAWS, SETTINGS, assessment, construct, enforced_floor
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.transport_response_evaluation import TransportResponseEvaluation
from wide_transfer.verify_public_response import verify


def study(setting, output):
    seal = verify()
    family, regime = SETTINGS[setting]
    arms = {"public_response": PublicResponseEvaluation, "response_transport": TransportResponseEvaluation}
    panels = {arm: factory("transport-response-engineering", FAMILIES, construct, LAWS.__getitem__,
                           lambda *_: (.25, 1.), enforced_floor) for arm, factory in arms.items()}
    rows = [dict(arm=arm, response_lock=seal, **assessment(panels[arm], family, regime, draw))
            for draw, arm in product(DRAWS, panels)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "engineering.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=SETTINGS)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))

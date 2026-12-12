"""Exercise the complete spatial proposal cycle on previously disclosed tasks."""

import argparse
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.repeated_action_panel import FAMILIES as REPEATED, RepeatedActionEpisodes
from wide_transfer.spatial_evaluation import MATCHED, SpatialEvaluation
from wide_transfer.structured_panel import FAMILIES as STRUCTURED, StructuredEpisodes


FAMILIES = {"cube": REPEATED["cube"], "freeway": STRUCTURED["freeway"]}
DRAWS = range(896000, 896004)


def known(family, regime, switch, source):
    ctor = RepeatedActionEpisodes if family == "cube" else StructuredEpisodes
    return ctor(family, regime, switch, source)


def develop(family, shard, output):
    evaluation = SpatialEvaluation("categorical-integration-development", FAMILIES, known, lambda _: MATCHED)
    rows = []
    for regime in MATCHED:
        case = evaluation.case(family, regime, DRAWS[shard])
        stages = case["mechanism"]
        key = "initial" if regime == "stationary" else str(case["cutoff"] - case["switch"])
        actual = case["checkpoints"][key]
        rows.append(dict(family=family, regime=regime, draw=case["draw"], value=actual["value"],
                         approved=actual["policy"] is not None, control_value=case["comparator"],
                         **{name: stages[name] for name in ("initial_spatial", "proposed_spatial", "certified_spatial",
                                                           "fresh_spatial", "guard_alarm", "risky")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "spatial-integration.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--shard", type=int, choices=range(len(DRAWS)), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.family, args.shard, args.output)

"""Bound gain when one component of the observed releases reaches the payout ceiling."""

import argparse
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.evidence_frontier_secondary_report import records
from wide_transfer.oracle_bracket import compare


def report(source, output):
    seal = design.lock()
    comparisons = 4 * sum(len(design.regimes(family)) for family in design.WITNESSES)
    tail = .05 / comparisons
    rows = []
    for family in design.WITNESSES:
        measurements = records(source, family, seal)
        floor = design.FAMILIES[family].baseline
        for law in design.regimes(family):
            samples = [measurements[law, draw] for draw in DRAWS]
            feasible = [sample[2] for sample in samples]
            for clock, value_column, active_column in (("sampled", 0, 3), ("final", 1, 4)):
                payout = [sample[value_column] for sample in samples]
                live = [sample[active_column] for sample in samples]
                if any(value != floor for value, active in zip(payout, live, strict=True) if not active):
                    raise ValueError("a checkpoint without a release must pay retreat")
                replacements = {
                    "quality": [1. if active else floor for active in live],
                    "availability": [value if active else 1. for value, active in zip(payout, live, strict=True)],
                }
                for name, improved in replacements.items():
                    bound = compare(improved, feasible, [1.] * len(DRAWS), floor, .8, tail)
                    rows.append(dict(family=family, regime=law, checkpoint=clock, perfect=name, draws=len(DRAWS),
                                     live=sum(live), payout=mean(payout), optimistic_payout=mean(improved),
                                     optimistic_gain=(mean(improved) - floor) / (1 - floor), witness=mean(feasible),
                                     margin_upper=bound.target_margin_upper, shortfall=bound.shortfall))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))

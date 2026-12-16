"""Locate logged feedback shortfalls before and after independent certification."""

import argparse
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.logged_feedback_control import DRAWS, panel, verified_rows
from wide_transfer.oracle_bracket import compare


def report(source, output):
    cases = verified_rows(source)
    tail = .05 / (2 * 2 * 3 * len(cases))
    results = []
    for (family, law, arm), by_draw in cases.items():
        floor = panel.FAMILIES[family].baseline
        rows = [by_draw[draw] for draw in DRAWS]
        candidates = [float(row["candidate"]) for row in rows]
        witness = [float(row["feasible"]) for row in rows]
        audits = [row["approved"] == "True" for row in rows]
        agreement = [float(row["witness_path_agreement"]) for row in rows if row["witness_path_agreement"]]
        feasible_gain = mean(witness) - floor
        fitted_gain = mean(candidates) - floor
        for checkpoint in ("clock", "final"):
            values = [float(row[f"{checkpoint}_return"]) for row in rows]
            released = [row[f"{checkpoint}_live"] == "True" for row in rows]
            no_approval = mean(value - floor if not approved else 0.
                               for value, approved in zip(candidates, audits, strict=True))
            no_release = mean(value - floor if approved and not live else 0.
                              for value, approved, live in zip(candidates, audits, released, strict=True))
            if not isclose(fitted_gain - mean(values) + floor, no_approval + no_release, abs_tol=1e-10):
                raise ValueError(f"checkpoint payout does not agree with its recorded candidate and release: {family}/{law}/{arm}")
            perfect_live = [1. if live else floor for live in released]
            for target in (.8, .9):
                quality = compare(candidates, witness, [1.] * len(rows), floor, target, tail)
                availability = compare(perfect_live, witness, [1.] * len(rows), floor, target, tail)
                results.append(dict(family=family, regime=law, arm=arm, checkpoint=checkpoint, target=target,
                                    feasible_gain=feasible_gain, candidate_gain=fitted_gain,
                                    released_gain=mean(values) - floor,
                                    disagreement_rate=1 - mean(agreement) if agreement else None,
                                    audited=sum(audits), live=sum(released), no_approval_loss=no_approval,
                                    no_release_loss=no_release, candidate_ceiling_margin_upper=quality.target_margin_upper,
                                    candidate_ceiling_shortfall=quality.shortfall,
                                    perfect_quality_margin_upper=availability.target_margin_upper,
                                    perfect_quality_shortfall=availability.shortfall))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    report(**vars(parser.parse_args()))

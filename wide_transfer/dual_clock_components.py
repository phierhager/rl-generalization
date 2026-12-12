"""Distinguish limited availability from limited policy quality at two recovery clocks."""

import argparse
from csv import DictReader
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import relative_feedback_native_panel, structural_portfolio_panel
from wide_transfer.certified_feedback_switch_study import DRAWS
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.monitored_stage_counts import verified_family
from wide_transfer.oracle_bracket import compare
from wide_transfer.study import ticket_at


PANELS = {"relative_feedback": relative_feedback_native_panel, "structural_portfolio": structural_portfolio_panel}
POINTS = ("clock", "final")
TARGETS = (.80, .90)
ALPHA = .05


def source_fields(row, floor):
    final = row["checkpoints"][str(RECOVERY)]
    clock = row["clock"]
    lookup = row["learner"]["tickets"]
    edit, cutoff = row["switch"], row["cutoff"]
    if not edit + EARLY <= clock["time"] <= cutoff:
        raise ValueError("the sampled clock does not belong to the registered recovery interval")
    for time, fields in ((clock["time"], clock), (cutoff, final)):
        if (ticket_at(lookup, time) != fields["policy"] or not floor <= fields["value"] <= 1
                or (fields["policy"] is None and fields["value"] != floor)):
            raise ValueError("the assessed value does not match the release state at its checkpoint")
    lower, upper = (row["attainable_oracle"][key] for key in ("lower", "upper"))
    if not floor <= lower <= upper <= 1:
        raise ValueError("the matched oracle bracket is invalid")
    return dict(clock=clock["value"], clock_live=clock["policy"] is not None, final=final["value"],
                final_live=final["policy"] is not None, lower=lower, upper=upper)


def attribution(rows, floor, point, target, tail, public=None):
    values = [row[point] for row in rows]
    active = [row[f"{point}_live"] for row in rows]
    lower = [row["lower"] if public is None else public for row in rows]
    upper = [row["upper"] if public is None else public for row in rows]
    quality_oracle = [bound if live else floor for bound, live in zip(upper, active, strict=True)]
    availability_oracle = [value if live else bound for value, bound, live in zip(values, upper, active, strict=True)]
    adjusted_quality = compare(quality_oracle, lower, upper, floor, target, tail)
    adjusted_availability = compare(availability_oracle, lower, upper, floor, target, tail)
    measured = [value - floor for value, live in zip(values, active, strict=True) if live]
    return dict(active=sum(active), draws=len(rows), value=mean(values),
                gain_given_active=mean(measured) if measured else None, oracle_feasible_mean=mean(lower), oracle_upper_mean=mean(upper),
                perfect_quality_mean=mean(quality_oracle), perfect_availability_mean=mean(availability_oracle),
                perfect_quality_margin_upper=adjusted_quality.target_margin_upper,
                perfect_availability_margin_upper=adjusted_availability.target_margin_upper,
                perfect_quality_shortfall=adjusted_quality.shortfall, perfect_availability_shortfall=adjusted_availability.shortfall)


def study(panel, family, source, output, public_oracle=None):
    design = PANELS[panel]
    spec = design.FAMILIES[family]
    groups = verified_family(design, DRAWS, family, source, source_fields)
    exact = {}
    if public_oracle is not None:
        with public_oracle.open(newline="") as handle:
            exact = {row["regime"]: float(row["expected_payout"]) for row in DictReader(handle) if row["family"] == family}
        if exact.keys() != groups.keys() or not all(spec.baseline <= val <= 1 for val in exact.values()):
            raise ValueError("the exact public oracle must cover every registered law")

    prefix = f"{panel}-{family}".replace("_", "-")
    registered = Path(__file__).parent / f"{prefix}-cells.csv"
    if registered.is_file():
        with registered.open(newline="") as handle:
            for row in DictReader(handle):
                for point in POINTS:
                    empirical = mean(result[point] for result in groups[row["regime"]])
                    if not isclose(empirical, float(row[f"{point}_value"]), abs_tol=1e-12, rel_tol=0):
                        raise ValueError("the replayed gain does not match the verified qualification report")

    families = sum(spec.qualified for spec in design.FAMILIES.values())
    tail = ALPHA / (2 * len(POINTS) * len(TARGETS) * len(groups) * families)
    summary = []
    for regime, examples in groups.items():
        for point in POINTS:
            for target in TARGETS:
                components = attribution(examples, spec.baseline, point, target, tail, exact.get(regime))
                summary.append(dict(panel=panel, family=family, regime=regime, point=point, target=target,
                                    exact_public=public_oracle is not None, **components))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "dual-clock-components.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, choices=PANELS)
    parser.add_argument("--family", required=True)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--public-oracle", type=Path)
    study(**vars(parser.parse_args()))

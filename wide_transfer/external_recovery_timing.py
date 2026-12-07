"""Compare released gain at matching checkpoints after a hidden change."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv, write_json
from wide_transfer import (archive_companion, archived_study, continual_study, inventory_study, repeated_action_study,
                           replanning_study, resource_study, spatial_companion, spatial_study, stochastic_study,
                           structured_study)
from wide_transfer.continual_evaluation import EARLY, MIDDLE, RECOVERY
from wide_transfer.external_evidence import ROOT, checked_sources
from wide_transfer.monitored_stage_counts import PANELS, checkpoint_changes, checkpoint_history, verified_family
from wide_transfer.panel import REGIMES


STUDIES = {
    "continual": continual_study, "structured": structured_study, "repeated": repeated_action_study,
    "spatial": spatial_study, "spatial_swimmer": spatial_companion, "stochastic": stochastic_study,
    "archive_boxoban": archived_study, "archive_cheetah": archived_study, "archive_companion": archive_companion,
    "resource_job_shop": resource_study, "replanning_rings": replanning_study, "replanning_inventory": inventory_study,
    "replanning_lander": replanning_study, **{name: study for name, (study, _) in PANELS.items()},
}
CHECKPOINTS = (EARLY, MIDDLE, RECOVERY)
TOLERANCE = 1e-12


def report(root, output):
    first = {}
    rows, modes = [], defaultdict(list)
    for panel, (family, mode), cell, _ in checked_sources(root):
        first_panel = first.setdefault(family, panel)
        if panel not in STUDIES or mode == "stationary":
            continue
        replicated = panel != first_panel
        floor = STUDIES[panel].PANEL.families[family].baseline
        width = 1 - floor
        early = (float(cell["early_value"]) - floor) / width
        middle = (float(cell["middle_value"]) - floor) / width
        final = float(cell["fraction"])
        if any(not -1 <= value <= 1 + TOLERANCE for value in (early, middle, final)):
            raise ValueError(f"invalid gain in {panel}/{family}/{mode}")
        row = dict(family=family, panel=panel, regime=mode, replication=replicated, draws=int(cell["draws"]),
                   **{f"gain_{clock}": value for clock, value in zip(CHECKPOINTS, (early, middle, final), strict=True)})
        rows.append(row)
        if not replicated:
            modes[mode].append((early, middle, final))

    statistics = {}
    for mode in REGIMES[1:]:
        values = modes[mode]
        if values:
            counts = dict(conditions=len(values),
                          declining_by_recovery=sum(final < max(early, middle) - TOLERANCE for early, middle, final in values),
                          gain_only_after_middle=sum(max(early, middle) <= TOLERANCE < final for early, middle, final in values))
            for index, clock in enumerate(CHECKPOINTS):
                counts[f"positive_gain_{clock}"] = sum(row[index] > TOLERANCE for row in values)
                counts[f"mean_gain_{clock}"] = mean(row[index] for row in values)
            statistics[mode] = counts
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "external-recovery-timing.csv", rows)
    write_json(output / "external-recovery-timing.json", dict(checkpoints=CHECKPOINTS, first_family_assessments=statistics))
    return statistics


def matched_report(panel, family, source, output):
    study = STUDIES[panel]
    draws = PANELS[panel][1] if panel in PANELS else range(study.DRAW_BASE, study.DRAW_BASE + study.DRAWS)
    cells = {mode: row for name, (task, mode), row, _ in checked_sources(ROOT) if name == panel and task == family}
    if cells.keys() != set(REGIMES):
        raise ValueError("matched recovery assessment requires a complete published family")
    groups = verified_family(study, draws, family, source,
                             lambda row, floor: {"checkpoints": checkpoint_history(row, floor)})
    floor = study.PANEL.families[family].baseline
    for mode, rows in groups.items():
        cell = cells[mode]
        for clock, field in ((EARLY, "early_value"), (MIDDLE, "middle_value")):
            actual = mean(row["checkpoints"][clock][1] for row in rows)
            if not isclose(actual, float(cell[field]), rel_tol=0, abs_tol=TOLERANCE):
                raise ValueError(f"the paired {clock} checkpoint did not match the published {family}/{mode} mean")
        if mode != "stationary":
            final = [row["checkpoints"][RECOVERY] for row in rows]
            gain = (mean(value for _, value in final) - floor) / (1 - floor)
            if (not isclose(gain, float(cell["fraction"]), rel_tol=0, abs_tol=TOLERANCE)
                    or sum(policy is not None for policy, _ in final) != int(cell["approved"])):
                raise ValueError(f"the paired final checkpoint did not match the published {family}/{mode} results")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "checkpoint-changes.csv", list(checkpoint_changes(panel, family, groups, floor)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=STUDIES)
    parser.add_argument("--family")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    if args.panel and args.family and args.input:
        matched_report(args.panel, args.family, args.input, args.output)
    elif args.panel or args.family or args.input:
        parser.error("matched recovery assessment uses --panel, --family, and --input together")
    else:
        print(report(ROOT, args.output))

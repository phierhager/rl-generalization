"""Compare released gain at matching checkpoints after a hidden change."""

import argparse
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv, write_json
from wide_transfer import (archive_companion, archived_study, checked_command_study, continual_study, inventory_study,
                           repeated_action_study, replanning_study, resource_study, spatial_companion, spatial_study,
                           stochastic_study, structured_study)
from wide_transfer import (adaptive_novel_panel, checked_progress_panel, evidence_frontier_panel,
                           response_generalization_panel, transport_response_panel)
from wide_transfer.continual_evaluation import EARLY, MIDDLE, RECOVERY
from wide_transfer.certified_feedback_switch_study import DRAWS as RELATIVE_DRAWS
from wide_transfer.external_evidence import ALPHA, MONITORED_PANELS, ROOT, TWO_RECOVERY_CLOCKS, checked_sources, mean_radius
from wide_transfer.monitored_stage_counts import PANELS, checkpoint_changes, checkpoint_trace, verified_family
from wide_transfer.panel import REGIMES
from wide_transfer import (completion_portfolio_panel, motion_portfolio_panel, relative_feedback_native_panel,
                           structural_portfolio_panel, temporal_portfolio_panel)


STUDIES = {
    "continual": continual_study, "structured": structured_study, "repeated": repeated_action_study,
    "spatial": spatial_study, "spatial_swimmer": spatial_companion, "stochastic": stochastic_study,
    "archive_boxoban": archived_study, "archive_cheetah": archived_study, "archive_companion": archive_companion,
    "resource_job_shop": resource_study, "replanning_rings": replanning_study, "replanning_inventory": inventory_study,
    "replanning_lander": replanning_study, "checked_command": checked_command_study,
    "relative_feedback": relative_feedback_native_panel,
    "structural_portfolio": structural_portfolio_panel,
    "temporal_portfolio": temporal_portfolio_panel,
    "motion_portfolio": motion_portfolio_panel,
    "completion_portfolio": completion_portfolio_panel,
    "adaptive_novel": adaptive_novel_panel,
    "public_response": response_generalization_panel,
    "transport_response": transport_response_panel,
    "evidence_frontier": evidence_frontier_panel,
    "checked_progress": checked_progress_panel,
    **{name: study for name, (study, _) in PANELS.items()},
}
CHECKPOINTS = (EARLY, MIDDLE, RECOVERY)
TOLERANCE = 1e-12


def uniform_clock_bound(cell, witness, floor, tail):
    availability = float(cell["active_clock"])
    if not 0 <= availability <= 1 or witness is None:
        raise ValueError("the uniform clock bound requires measured availability and an independent witness")
    upper = min(1.0, availability + mean_radius(tail, int(cell["draws"])))
    feasible = (float(witness["value"]) - floor) / (1 - floor)
    witness_lower = feasible if witness.get("exact_public") else max(0.0, feasible - mean_radius(tail, int(witness["draws"])))
    ratio = min(1.0, upper / witness_lower) if witness_lower > 0 else None
    return dict(leased_clock_fraction=availability, leased_clock_upper=upper, clock_witness_lower=witness_lower,
                clock_oracle_fraction_upper=ratio, clock_below_80=ratio is not None and ratio < .80)


def report(root, output):
    first = {}
    rows, modes = [], defaultdict(list)
    sources = list(checked_sources(root))
    clock_cells = sum(panel in MONITORED_PANELS and mode != "stationary" for panel, (_, mode), _, _ in sources)
    for panel, (family, mode), cell, witness in sources:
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
        if panel in MONITORED_PANELS:
            row.update(uniform_clock_bound(cell, witness, floor, ALPHA / (2 * clock_cells)))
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
    bound = dict(conditions=clock_cells, simultaneous_error=ALPHA,
                 below_80=sum(row.get("clock_below_80", False) for row in rows),
                 positive_witness=sum((row.get("clock_witness_lower") or 0) > 0 for row in rows))
    write_json(output / "external-recovery-timing.json", dict(checkpoints=CHECKPOINTS, first_family_assessments=statistics,
                                                               uniform_clock=bound))
    return statistics


def matched_report(panel, family, source, output):
    study = STUDIES[panel]
    if panel in PANELS:
        draws = PANELS[panel][1]
    elif panel == "checked_command":
        draws = study.QUALIFICATION_DRAWS
    elif panel in TWO_RECOVERY_CLOCKS:
        draws = RELATIVE_DRAWS
    else:
        draws = range(study.DRAW_BASE, study.DRAW_BASE + study.DRAWS)
    cells = {mode: row for name, (task, mode), row, _ in checked_sources(ROOT) if name == panel and task == family}
    if cells.keys() != set(REGIMES):
        raise ValueError("matched recovery assessment requires a complete published family")
    groups = verified_family(study, draws, family, source, checkpoint_trace)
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

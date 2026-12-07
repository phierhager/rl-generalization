"""Compare released gain at matching checkpoints after a hidden change."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv, write_json
from wide_transfer import (archive_companion, archived_study, continual_study, inventory_study, repeated_action_study,
                           replanning_study, resource_study, spatial_companion, spatial_study, stochastic_study,
                           structured_study)
from wide_transfer.continual_evaluation import EARLY, MIDDLE, RECOVERY
from wide_transfer.external_evidence import ROOT, checked_sources
from wide_transfer.monitored_stage_counts import PANELS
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(report(ROOT, parser.parse_args().output))

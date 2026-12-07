"""Report which parts of the frozen learners ran on the completed external cohorts."""

import argparse
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv, write_json
from wide_transfer.external_evidence import ROOT, checked_sources, optional_number
from wide_transfer.panel import REGIMES


STAGES = (
    "reward_discovered", "approved", "repaired", "rolling_after_shift", "transported", "proposed_goal_view",
    "certified_goal_view", "certified_responses", "frequency_alarm", "remap_proposed", "remap_released",
    "archived_offer", "archived_certificate", "latent_certificate", "inverse_offered", "inverse_live",
    "replanner_offered", "replanner_live", "available", "pulse_alarm", "false_pulse_alarm",
    "released_after_change", "selected_translation", "marker_offered", "marker_live", "memory_offered",
    "memory_live", "availability_offered", "availability_live", "early_alarm", "fresh_proof",
    "recertified_active", "context_repair", "identified_repair_live", "ranking_offered", "ranking_live",
)
SCORES = ("bank_value", "selected_value", "latent_decoded", "latent_probes", "delta_lower", "replan_lower",
          "context_probes", "identified_commands", "shadow_value", "shadow_protected")


def stage_rows(root):
    first = {}
    for panel, (family, regime), row, _ in checked_sources(root):
        replication = first.setdefault(family, panel) != panel
        draws = int(row.get("draws") or row["n"])
        fitted = optional_number(row, "fitted", int)
        record = dict(panel=panel, family=family, regime=regime, replication=replication, draws=draws, fitted=fitted)
        for event in STAGES:
            count = optional_number(row, event, int)
            denominator = fitted if event == "reward_discovered" else draws
            if count is not None and denominator is not None and not 0 <= count <= denominator:
                raise ValueError(f"invalid {event} count in {panel}/{family}/{regime}")
            record[event] = count
        record.update({score: optional_number(row, score, float) for score in SCORES})
        yield record


def stages_for(rows):
    event_counts = {}
    for event in STAGES:
        selected = [row for row in rows if row[event] is not None]
        denominator = "fitted" if event == "reward_discovered" else "draws"
        selected = [row for row in selected if row[denominator] is not None]
        if selected:
            event_counts[event] = dict(families=len({row["family"] for row in selected}), conditions=len(selected),
                                       draws_measured=sum(row[denominator] for row in selected),
                                       draws_with_event=sum(row[event] for row in selected))
    scores = {}
    for score in SCORES:
        observed = [row[score] for row in rows if row[score] is not None]
        if observed:
            scores[score] = dict(conditions=len(observed), median=median(observed))
    return dict(events=event_counts, scores=scores)


def report(root, output):
    rows = list(stage_rows(root))
    first = [row for row in rows if not row["replication"]]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "external-mechanisms.csv", rows)
    panels = sorted({row["panel"] for row in rows})
    write_json(output / "external-mechanisms.json", dict(
        first_assessments={mode: stages_for([row for row in first if row["regime"] == mode]) for mode in REGIMES},
        by_learner_and_regime={panel: {mode: stages_for([row for row in rows if (row["panel"], row["regime"]) == (panel, mode)])
                                      for mode in REGIMES} for panel in panels}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(ROOT, parser.parse_args().output)

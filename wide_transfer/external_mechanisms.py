"""Report which parts of the frozen learners ran on the completed external cohorts."""

import argparse
from pathlib import Path
from statistics import median

from confirmatory.study import write_csv, write_json
from wide_transfer.adaptive_structure_evaluation import STAGES as ADAPTIVE_STAGES
from wide_transfer.checked_progress_evaluation import STAGES as PROGRESS_STAGES
from wide_transfer.external_evidence import ALPHA, MONITORED_PANELS, ROOT, checked_sources, mean_radius, optional_number
from wide_transfer.panel import REGIMES
from wide_transfer.public_response_evaluation import STAGES as RESPONSE_STAGES
from wide_transfer.study import upper_binomial
from wide_transfer.transport_response_evaluation import STAGES as TRANSPORT_STAGES


STAGES = (
    "reward_discovered", "approved", "repaired", "rolling_after_shift", "transported", "proposed_goal_view",
    "certified_goal_view", "certified_responses", "frequency_alarm", "remap_proposed", "remap_released",
    "archived_offer", "archived_certificate", "latent_certificate", "inverse_offered", "inverse_live",
    "replanner_offered", "replanner_live", "available", "pulse_alarm", "false_pulse_alarm",
    "released_after_change", "selected_translation", "marker_offered", "marker_live", "memory_offered",
    "memory_live", "availability_offered", "availability_live", "early_alarm", "fresh_proof",
    "recertified_active", "context_repair", "identified_repair_live", "ranking_offered", "ranking_live",
    "feedback_offered", "feedback_at_initial", "feedback_at_clock", "feedback_at_cutoff",
    "assignment_offered", "assignment_initial", "assignment_clock", "assignment_cutoff",
    "structural_repair_attempted", "early_structural_release",
    "window_offered", "window_initial", "window_clock", "window_final", "calibrated_before_edit",
    "coverage_offered", "coverage_initial", "coverage_clock", "coverage_final",
    "layout_repair_attempted", "layout_repair_certified",
    "completion_offered", "completion_initial", "completion_clock", "completion_final",
    "completion_repair_attempted", "completion_repair_certified",
    *ADAPTIVE_STAGES, *RESPONSE_STAGES, *TRANSPORT_STAGES, *PROGRESS_STAGES,
)
SCORES = ("bank_value", "selected_value", "latent_decoded", "latent_probes", "delta_lower", "replan_lower",
          "context_probes", "identified_commands", "shadow_value", "shadow_protected")


def component_bounds(cell, witness, draws, tail):
    live = int(cell["approved"])
    gain = float(cell["fraction"])
    if not 0 <= live <= draws or not 0 <= gain <= live / draws + 1e-12:
        raise ValueError("the recorded checkpoint gain exceeds live policy availability")
    # Perfect live policies earn no gain on draws that still use retreat.
    quality_only = upper_binomial(live, draws, tail)
    # Perfect releases on formerly missing draws keep the observed live returns.
    availability_only = min(1.0, gain + (1 - live / draws) + mean_radius(tail, draws))
    feasible = (float(witness["value"]) - .25) / .75
    feasible_lower = feasible if witness.get("exact_public") else max(0.0, feasible - mean_radius(tail, int(witness["draws"])))
    return dict(oracle_gain_lower=feasible_lower,
                perfect_quality_oracle_fraction_upper=min(1.0, quality_only / feasible_lower) if feasible_lower else None,
                perfect_availability_oracle_fraction_upper=min(1.0, availability_only / feasible_lower)
                if feasible_lower else None,
                perfect_quality_below_80=quality_only < .8 * feasible_lower,
                perfect_availability_below_80=availability_only < .8 * feasible_lower)


def stage_rows(root):
    first = {}
    sources = list(checked_sources(root))
    monitored = sum(panel in MONITORED_PANELS for panel, _, _, _ in sources)
    for panel, (family, regime), row, witness in sources:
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
        if panel in MONITORED_PANELS:
            record.update(component_bounds(row, witness, draws, ALPHA / (3 * monitored)))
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
    measured = [row for row in rows if "oracle_gain_lower" in row]
    bounds = dict(conditions=len(measured), positive_witness=sum(r["oracle_gain_lower"] > 0 for r in measured),
                  quality_alone_below_80=sum(r["perfect_quality_below_80"] for r in measured),
                  availability_alone_below_80=sum(r["perfect_availability_below_80"] for r in measured),
                  simultaneous_error=ALPHA)
    write_json(output / "external-mechanisms.json", dict(component_bounds=bounds,
        first_assessments={mode: stages_for([row for row in first if row["regime"] == mode]) for mode in REGIMES},
        by_learner_and_regime={panel: {mode: stages_for([row for row in rows if (row["panel"], row["regime"]) == (panel, mode)])
                                      for mode in REGIMES} for panel in panels}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(ROOT, parser.parse_args().output)

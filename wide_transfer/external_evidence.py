"""Compile completed external evaluations and independent oracle shortfall bounds."""

import argparse
from collections import Counter
from csv import DictReader
from math import isclose, log, nextafter, sqrt
from pathlib import Path

from confirmatory.study import read_json, write_csv, write_json
from wide_transfer.oracle_gap import index
from wide_transfer.panel import REGIMES
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial


ROOT = Path(__file__).resolve().parent
PANELS = (
    ("original", "panel-v1-cells", None),
    ("evidence", "evidence-v2-cells", None),
    ("typed", "typed-v3-cells", None),
    ("envelope", "envelope-v4-cells", "envelope-witness"),
    ("transport", "transport-v5-cells", "transport-witness"),
    ("continual", "continual-v6-cells", "continual-witness"),
    ("structured", "structured-v7-cells", "structured-v7-witness"),
    ("repeated", "repeated-v8-cells", "repeated-v8-witness"),
    ("spatial", "spatial-v9-cells", "spatial-v9-witness"),
    ("spatial_swimmer", "spatial-v9-companion-cells", "stochastic-v10-witness"),
    ("stochastic", "stochastic-v10-cells", "stochastic-v10-witness"),
    ("archive_boxoban", "archive-boxoban-cells", "archive-boxoban-witness"),
    ("archive_cheetah", "archive-cheetah-cells", "archive-cheetah-witness"),
    ("archive_companion", "archive-top-spin-cells", "archive-top-spin-witness"),
    ("resource_job_shop", "resource-job-shop-cells", None),
    ("replanning_rings", "replanning-rings-cells", "replanning-native-witness"),
    ("replanning_inventory", "replanning-inventory-cells", None),
    ("replanning_lander", "replanning-lander-cells", "lander-public-witness"),
)
MONITORED_PANELS = {
    "live_response": ("bin_pack", "breakout", "fish_swim"),
    "certified_feedback": ("space_invaders", "insert_peg", "search_and_rescue"),
    "available_feedback": ("connector", "bipedal_walker", "level_foraging"),
    "knapsack_available": ("knapsack",),
    "partial_repair": ("graph_coloring", "capacitated_routing", "hopper"),
    "checked_command": ("procedural_lqr", "seaquest", "open_spiel_nim"),
    "relative_feedback": ("battleship", "double_pendulum", "sudoku"),
    "structural_portfolio": ("flat_pack", "liars_dice", "car_racing"),
    "temporal_portfolio": ("quadruple_tank", "dots_and_boxes", "cleaner"),
    "motion_portfolio": ("robot_warehouse", "oshi_zumo", "orbital_rendezvous"),
    "completion_portfolio": ("open_spiel_pig", "multi_spanning_tree", "microgrid_dispatch"),
    "adaptive_novel": ("flexible_payload_gantry", "latent_asset_maintenance", "open_spiel_yacht"),
    "public_response": ("open_spiel_hanabi", "chaotic_synchronization", "delayed_diagnosis"),
    "transport_response": ("open_spiel_bargaining", "hidden_workload_cache", "reaction_diffusion_field"),
    "evidence_frontier": ("perishable_reservation_matching", "stick_slip_harvester", "delayed_erasure_link"),
    "checked_progress": ("open_spiel_othello", "gyroscopic_pointing", "latent_collateral_allocation"),
}
TWO_RECOVERY_CLOCKS = frozenset(("relative_feedback", "structural_portfolio", "temporal_portfolio", "motion_portfolio",
                                "completion_portfolio", "adaptive_novel", "public_response", "transport_response",
                                "evidence_frontier", "checked_progress", "partial_transport"))
PARTIAL_TRANSPORT_FAMILIES = ("oware", "bistable_actuator", "qubit_preparation")
NATIVE_WITNESSES = {
    "live_response": "live-response-witness.csv",
    "relative_feedback": "relative-feedback-native-witness.csv",
    "structural_portfolio": "structural-portfolio-native-witness.csv",
    "temporal_portfolio": "temporal-portfolio-native-witnesses.csv",
    "motion_portfolio": "motion-portfolio-native-witness.csv",
    "completion_portfolio": "completion-portfolio-native-witness.csv",
    "adaptive_novel": "adaptive-novel-panel-witness.csv",
    "public_response": "public-response-panel-witness.csv",
    "transport_response": "transport-response-panel-witness.csv",
    "evidence_frontier": "evidence-frontier-panel-witness.csv",
    "checked_progress": "checked-progress-panel-witness.csv",
}
PUBLIC_ORACLES = {
    ("relative_feedback", "battleship"): "battleship-public-information.csv",
    ("structural_portfolio", "liars_dice"): "structural-portfolio-liars-dice-oracle.csv",
    ("temporal_portfolio", "cleaner"): "temporal-portfolio-cleaner-oracle.csv",
    ("temporal_portfolio", "dots_and_boxes"): "temporal-portfolio-dots-and-boxes-oracle.csv",
    ("motion_portfolio", "oshi_zumo"): "motion-portfolio-oshi-zumo-oracle.csv",
    ("completion_portfolio", "open_spiel_pig"): "completion-portfolio-open-spiel-pig-oracle.csv",
}
PUBLIC_WITNESSES = {
    ("motion_portfolio", "robot_warehouse"): ("robot-warehouse-public-information.csv", "two_available"),
    ("motion_portfolio", "orbital_rendezvous"): ("orbital-rendezvous-public-information.csv", "inverted_transition"),
    ("completion_portfolio", "multi_spanning_tree"): ("mmst-public-information.csv", "robust"),
    ("completion_portfolio", "microgrid_dispatch"): ("microgrid-public-information.csv", "public_upper_heat"),
}
STATE_INFORMED_WITNESSES = {
    ("structural_portfolio", "flat_pack"),
    ("completion_portfolio", "multi_spanning_tree"),
    ("completion_portfolio", "microgrid_dispatch"),
}
MONITORED_DRAWS = 256
NATIVE_DRAWS = 64
ALPHA = 0.05


def checked_sources(root):
    for name, cells, witness_file in PANELS:
        all_cells = index(root / f"{cells}.csv")
        qualifying = {key: row for key, row in all_cells.items() if row.get("qualified", "True") == "True"}
        expected = {(family, regime) for family, _ in qualifying for regime in REGIMES}
        if not qualifying or qualifying.keys() != expected:
            raise ValueError(f"the completed source {cells} does not cover all regimes")
        witness_arm = "public_pose_history" if name == "replanning_lander" else None
        witnesses = index(root / f"{witness_file}.csv", witness_arm) if witness_file else {}
        if name == "replanning_lander" and not qualifying.keys() <= witnesses.keys():
            raise ValueError("the continuous landing witness must cover every matched regime")
        for key, row in qualifying.items():
            yield name, key, row, witnesses.get(key)
    yield from monitored_sources(root)
    yield from partial_transport_sources(root)


def monitored_sources(root):
    for panel, families in MONITORED_PANELS.items():
        for family in families:
            prefix = f"{panel}-{family}".replace("_", "-")
            path = root / f"{prefix}-cells.csv"
            if not path.exists():
                continue
            registered = index(path)
            expected = {(family, regime) for regime in REGIMES}
            if registered.keys() != expected or any(row["qualified"] != "True" or int(row["draws"]) != MONITORED_DRAWS
                                                    for row in registered.values()):
                raise ValueError(f"the completed source {path.name} does not cover the registered family")
            public_oracle = PUBLIC_ORACLES.get((panel, family))
            native_path = root / (public_oracle or NATIVE_WITNESSES.get(panel, f"{prefix}-witness.csv"))
            witnesses = index(native_path)
            companion = {}
            if family == "bipedal_walker":
                companion = index(root / "walker-catalogue-witness.csv", "pulse_dither")
                if companion.keys() != expected:
                    raise ValueError("the catalogue pulse witness must cover all BipedalWalker regimes")
            for (family, regime), row in registered.items():
                key = family, regime
                native = witnesses.get(key)
                if native is not None and public_oracle:
                    native = dict(native, value=native["expected_payout"], exact_public=True)
                if native is not None and panel == "checked_progress":
                    native = dict(native, public_feasible=True)
                if regime == "observation":
                    if (panel, family) in PUBLIC_WITNESSES:
                        filename, arm = PUBLIC_WITNESSES[panel, family]
                        with (root / filename).open(newline="") as handle:
                            visible, = (item for item in DictReader(handle) if item["arm"] == arm
                                        and item["regime"] == regime and item.get("family", family) == family)
                        native = dict(visible, public_feasible=True)
                    elif native is not None and (panel, family) in STATE_INFORMED_WITNESSES:
                        native = dict(native, state_informed=True)
                if native is None or int(native["draws"]) != NATIVE_DRAWS or not 0.25 <= float(native["value"]) <= 1.0:
                    raise ValueError(f"the independent witness is incomplete or invalid for {panel}/{family}/{regime}")
                diagnostic = companion.get(key, native)
                if int(diagnostic["draws"]) != NATIVE_DRAWS or not 0.25 <= float(diagnostic["value"]) <= 1.0:
                    raise ValueError(f"invalid catalogue witness for {family}/{regime}")
                yield panel, key, row, diagnostic


def partial_transport_sources(root):
    source = root / "partial-transport-panel-cells.csv"
    if not source.exists():
        return
    registered = {key: row for key, row in index(source, "partial_response").items() if row["qualified"] == "True"}
    witnesses = index(root / "partial-transport-panel-witness.csv")
    expected = {(family, regime) for family in PARTIAL_TRANSPORT_FAMILIES for regime in REGIMES}
    if registered.keys() != expected or witnesses.keys() != expected:
        raise ValueError("partial response evidence must cover each registered qualifying condition")
    for key, cell in registered.items():
        witness = witnesses[key]
        if (int(cell["draws"]) != MONITORED_DRAWS or int(witness["draws"]) != MONITORED_DRAWS
                or not 0 <= float(witness["registered_gain_lower"]) <= float(witness["value"]) - .25 <= .75):
            raise ValueError(f"invalid matched public witness for {key}")
        row = dict(cell, harm_upper=cell["unsafe_upper"], potentially_harmful=cell["risky"],
                   approved=cell["final_released"], fraction=(float(cell["final_value"]) - .25) / .75,
                   gain_pass=str(cell["sampled_oracle_80"] == cell["final_oracle_80"] == "True"))
        for point, raw in (("clock", "sampled"), ("final", "final")):
            row[f"{point}_value"] = cell[f"{raw}_value"]
            row[f"{point}_oracle_fraction_lower_point"] = (float(row[f"{point}_value"]) - .25) / .75
            for target in (80, 90):
                label, recorded = f"{point}_oracle_{target}", f"{raw}_oracle_{target}"
                row[f"{label}_pass"] = cell[recorded]
                row[f"{label}_margin_lower"] = cell[f"{recorded}_margin_lower"]
                row[f"{label}_feasible_gain_lower"] = witness["registered_gain_lower"]
        yield "partial_transport", key, row, dict(witness, public_feasible=True)


def oracle_witness(family, regime, row, tail, rings_failure):
    if family == "taxi" and row["mode"] == "full_state_dp" and float(row["value"]) == 1.0:
        return 1.0, "exact full-state value"
    if family == "top_spin":
        if regime != "dynamics":
            return 1.0, "exact full-state value"
        return 1 - 5.02e-16, "proven full-state lower bound"
    if family == "hungarian_rings":
        if regime != "dynamics":
            return 1.0, "exact full-state value"
        return nextafter(1 - rings_failure, 0.0), "proven full-state lower bound"
    success, draws = int(row["success"]), int(row["draws"])
    if not (0 <= success <= draws and draws > 0 and isclose(float(row["value"]), 0.25 + 0.75 * success / draws)):
        raise ValueError(f"the independent witness is not a bounded binary gain for {family}/{regime}")
    return lower_event(success, draws, tail), "independent witness lower bound"


def optional_number(row, field, convert):
    return convert(row[field]) if row.get(field) else None


def mean_radius(tail, draws):
    return sqrt(-log(tail) / (2 * draws))


def job_shop_witness(root, tail):
    with (root / "resource-job-shop-oracle-margins.csv").open(newline="") as handle:
        exact = {row["regime"]: (float(row["oracle_gain_upper"]) / 0.75, int(row["draws"]))
                 for row in DictReader(handle) if row["target"] == "0.8" and row["oracle_exact"] == "True"}
    with (root / "resource-job-shop-witness.csv").open(newline="") as handle:
        dynamics, = (row for row in DictReader(handle) if row["regime"] == "dynamics")
    feasible = (float(dynamics["value"]) - 0.25) / 0.75
    dynamics_draws = int(dynamics["draws"])
    if (exact.keys() != set(REGIMES) - {"dynamics"} or not 0 <= feasible <= 1 or dynamics_draws <= 0
            or any(not 0 <= gain <= 1 or draws <= 0 for gain, draws in exact.values())):
        raise ValueError("incomplete exact Job Shop comparison")
    verified = {regime: (max(0.0, gain - mean_radius(tail, draws)), "exact instance optima with a bounded-mean interval")
                for regime, (gain, draws) in exact.items()}
    verified["dynamics"] = (max(0.0, feasible - mean_radius(tail, dynamics_draws)),
                            "independent bounded-mean witness lower bound")
    return verified


def recovery_target(row, target):
    clocks = ("final", "clock")
    margin = min(float(row[f"{point}_oracle_{target}_margin_lower"]) for point in clocks)
    passed = all(row[f"{point}_oracle_{target}_pass"] == "True" for point in clocks)
    identifiable = all(float(row[f"{point}_oracle_{target}_feasible_gain_lower"]) > 0 for point in clocks)
    if passed != (margin >= 0 and identifiable):
        raise ValueError(f"pass flag disagrees with the registered {target}% recovery margins")
    return passed, margin


def report(root, output):
    sources = list(checked_sources(root))
    inventory = read_json(root / "inventory-oracle.json")
    rings_failure = read_json(root / "replanning-rings-bound.json")["stochastic_failure_upper"]
    comparisons = [(panel, witness) for panel, _, _, witness in sources
                   if witness is not None or panel in ("replanning_inventory", "resource_job_shop")]
    bounds = sum(2 + int(panel in TWO_RECOVERY_CLOCKS and witness is not None and not witness.get("exact_public"))
                 for panel, witness in comparisons)
    tail = ALPHA / bounds
    scheduling = job_shop_witness(root, tail)
    result = []
    first_panel = {}
    for panel, (family, regime), row, witness in sources:
        replication = first_panel.setdefault(family, panel) != panel
        n = int(row.get("draws") or row["n"])
        if panel in TWO_RECOVERY_CLOCKS:
            gain = (max(float(row["final_value"]), float(row["clock_value"])) - .25) / .75
            lower = None
        else:
            gain, lower = float(row["fraction"]), float(row["fraction_lower"])
        active = int(row["approved"])
        upper_harm = float(row["harm_upper"])
        conditional = optional_number(row, "conditional_harm_upper", float)
        paid_upper = optional_number(row, "paid_harm_upper", float)
        if (panel == "checked_command" or panel in TWO_RECOVERY_CLOCKS) and (paid_upper is None or not 0 <= paid_upper <= 1):
            raise ValueError(f"missing or invalid all-phase harm bound for {family}/{regime}")
        deployment_pass = upper_harm <= 0.05 and conditional is not None and conditional <= 0.05
        harm_pass = deployment_pass and (paid_upper is None or paid_upper <= 0.05)
        if row["risk_pass"] != str(harm_pass):
            raise ValueError(f"registered harm flag disagrees with its bounds for {panel}/{family}/{regime}")
        witness_lower, ratio_upper, kind = None, None, None
        oracle_fraction, margin_lower = None, None
        gain_pass_90, margin_90_lower = None, None
        gain_test = "reward-ceiling fraction"
        measured_gain = row["gain_pass"] == "True"
        if panel == "replanning_inventory":
            oracle = inventory[regime]
            if not isclose(float(row["oracle_upper_gain"]), oracle["oracle_payoff_upper"] - 0.25):
                raise ValueError(f"inventory gain disagrees with the registered exact oracle for {regime}")
            score = oracle["oracle"]
            witness_lower = nextafter(int(score["numerator"]) / int(score["denominator"]), 0.0)
            kind = "exact full-state value"
        if witness is not None and (panel in MONITORED_PANELS or panel == "partial_transport"):
            feasible = (float(witness["value"]) - 0.25) / 0.75
            if witness.get("exact_public"):
                witness_lower, kind = feasible, "exact public-information value"
            else:
                witness_lower = max(0.0, feasible - mean_radius(tail, int(witness["draws"])))
                if family == "bipedal_walker":
                    kind = "bounded mean for catalogue pulse witness"
                elif witness.get("public_feasible"):
                    kind = "independent public-information witness lower bound"
                elif witness.get("state_informed"):
                    kind = "state-informed bounded-mean witness lower bound"
                else:
                    kind = "independent bounded-mean witness lower bound"
        elif witness is not None:
            witness_lower, kind = oracle_witness(family, regime, witness, tail, rings_failure)
        if panel == "resource_job_shop":
            witness_lower, kind = scheduling[regime]
        known_oracle = panel in ("replanning_rings", "replanning_inventory")
        if panel in TWO_RECOVERY_CLOCKS:
            gain_test = "paired oracle margins at both recovery checkpoints"
            clocks = ("final", "clock")
            oracle_fraction = min(float(row[f"{point}_oracle_fraction_lower_point"]) for point in clocks)
            measured_gain, margin_lower = recovery_target(row, 80)
            gain_pass_90, margin_90_lower = recovery_target(row, 90)
        elif known_oracle or panel in MONITORED_PANELS:
            gain_test = "paired oracle margin"
            oracle_fraction = float(row["oracle_fraction"])
            margin_lower = float(row["oracle_margin_80_lower"])
            measured_gain = row["oracle_80_pass"] == "True"
            if measured_gain != (margin_lower >= 0 and (not known_oracle or witness_lower > 0)):
                raise ValueError(f"pass flag disagrees with the registered paired margin for {family}/{regime}")
        gain_upper, upper_basis = None, None
        if witness_lower is not None:
            if not 0 <= gain <= 1 or n <= 0:
                raise ValueError(f"witness requires a reward-ceiling normalized learner gain for {panel}/{family}/{regime}")
            if panel == "replanning_lander":
                if not 0 <= active <= n or gain > active / n:
                    raise ValueError("the released landing gain cannot exceed checkpoint availability")
                gain_upper = upper_binomial(active, n, tail)
                upper_basis = "checkpoint availability"
            else:
                gain_upper = min(1.0, gain + mean_radius(tail, n))
                upper_basis = "bounded means at both recovery checkpoints" if panel in TWO_RECOVERY_CLOCKS else "bounded mean"
            ratio_upper = min(1.0, gain_upper / witness_lower) if witness_lower > 0 else None
        result.append(dict(panel=panel, family=family, regime=regime, replication=replication, draws=n, gain=gain,
                           registered_gain_lower=lower, registered_gain_test=gain_test,
                           oracle_upper_fraction=oracle_fraction, registered_oracle_margin_80_lower=margin_lower,
                           registered_oracle_margin_90_lower=margin_90_lower, registered_gain_90_pass=gain_pass_90,
                           registered_gain_pass=measured_gain, harm_upper=upper_harm,
                           conditional_harm_upper=conditional, paid_harm_upper=paid_upper,
                           deployment_harm_pass=deployment_pass, harm_pass=harm_pass, joint_pass=measured_gain and harm_pass,
                           potentially_harmful=int(row.get("potential_harm") or row["potentially_harmful"]),
                           exposed=int(row["exposed"]), active=active,
                           checked_fits=optional_number(row, "fitted", int),
                           discovered_in_checked_fits=optional_number(row, "reward_discovered", int),
                           first_fit_bank_return=optional_number(row, "bank_value", float) if row.get("fitted") else None,
                           first_fit_selected_return=optional_number(row, "selected_value", float) if row.get("fitted") else None,
                           feasible_gain_lower=witness_lower, feasible_bound_kind=kind,
                           learner_gain_upper=gain_upper, learner_gain_upper_basis=upper_basis,
                           oracle_gain_fraction_upper=ratio_upper,
                           below_80=ratio_upper is not None and ratio_upper < 0.80))
    by_regime = {mode: summarize([row for row in result if row["regime"] == mode]) for mode in REGIMES}
    first_assessments = [row for row in result if not row["replication"]]
    summary = {**summarize(result), "regimes": by_regime, "joint_witness_bound_error": ALPHA,
               "first_family_assessments": {**summarize(first_assessments), "families": len(first_panel)}}
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "external-evidence.csv", result)
    write_json(output / "external-evidence.json", summary)
    return summary


def summarize(rows):
    shortfalls = [row for row in rows if row["below_80"]]
    paid = [row["paid_harm_upper"] for row in rows if row["paid_harm_upper"] is not None]
    two_clocks = [row for row in rows if row["panel"] in TWO_RECOVERY_CLOCKS]
    clock_groups = Counter((row["panel"], row["family"]) for row in two_clocks)
    group_80 = Counter((row["panel"], row["family"]) for row in two_clocks if row["joint_pass"])
    group_90 = Counter((row["panel"], row["family"]) for row in two_clocks if row["registered_gain_90_pass"] and row["harm_pass"])
    recovery = dict(conditions=len(two_clocks), family_assessments=len(clock_groups),
                    all_laws_assessed=sum(count == len(REGIMES) for count in clock_groups.values()),
                    joint_80=sum(group_80.values()), joint_90=sum(group_90.values()),
                    joint_80_all_laws=sum(count == len(REGIMES) for count in group_80.values()),
                    joint_90_all_laws=sum(count == len(REGIMES) for count in group_90.values()))
    return dict(qualifying=len(rows), joint_passes=sum(row["joint_pass"] for row in rows),
                harm_passes=sum(row["harm_pass"] for row in rows),
                paid_harm_measured=len(paid), paid_harm_passes=sum(bound <= .05 for bound in paid),
                zero_harm_insufficient_exposure=sum(row["potentially_harmful"] == 0 and not row["deployment_harm_pass"]
                                                    for row in rows),
                independent_feasible_comparisons=sum(row["feasible_bound_kind"] is not None for row in rows),
                demonstrated_shortfalls=len(shortfalls), shortfalls_with_harm_pass=sum(row["harm_pass"] for row in shortfalls),
                both_recovery_clocks=recovery,
                shortfalls_by_panel=dict(Counter(row["panel"] for row in shortfalls)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(report(ROOT, parser.parse_args().output))

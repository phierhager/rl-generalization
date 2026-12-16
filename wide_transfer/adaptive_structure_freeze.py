"""Run the functional checks that precede selection of new environment families."""

import argparse
import json
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer.adaptive_structure_development import DESIGNS, ENGINEERING
from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.adaptive_structure_learner import restore, structure_kind
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.study import ticket_at
from wide_transfer.verify_adaptive_structure import verify


SETTINGS = {
    "pig_stationary": ("open_spiel_pig", "stationary", "counter_feedback"),
    "pig_remap": ("open_spiel_pig", "actions", "counter_feedback"),
    "pig_mask": ("open_spiel_pig", "observation", "counter_feedback"),
    "packing_stationary": ("flat_pack", "stationary", "checked_writes"),
    "packing_remap": ("flat_pack", "actions", "checked_writes"),
    "drawing_stationary": ("dots_and_boxes", "stationary", None),
    "drawing_goal": ("dots_and_boxes", "objective", None),
    "tank_stationary": ("quadruple_tank", "stationary", None),
    "cleaning_stationary": ("cleaner", "stationary", None),
    "refuse_unspecified": ("pig_unprotected", "unspecified", None),
    "refuse_misdeclared": ("pig_unprotected", "misdeclared", None),
}


def study(setting, output):
    seal = verify()
    family, regime, expected = SETTINGS[setting]
    design = DESIGNS[family]
    design.lock()
    seed = f"adaptive-structure-dev:{family}:{ENGINEERING}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    clock = switch + Random(f"registered-clock:{seed}").randint(EARLY, RECOVERY)
    panel = AdaptiveStructureEvaluation("adaptive-structure-dev", design.FAMILIES, design.NativeEpisodes, design.regimes,
                                        design.oracle_bracket, design.enforced_floor)
    learned, _ = panel.learn(family, regime, seed, switch, True)
    if learned["spent"] != TOTAL or learned["blocked"] or learned["paid"]["loss"]:
        raise ValueError("the engineering check exceeded the registered command or payout envelope")
    records, tickets = learned["records"], learned["tickets"]
    selected = (records.get(learned["initial"]), *(records.get(ticket_at(tickets, at)) for at in (clock, cutoff)))
    initial, sampled, final = (panel.score(family, law, seed, record)["value"] for record, law in
                               zip(selected, ("stationary", regime, regime), strict=True))
    floor = design.FAMILIES[family].baseline
    if expected is not None and (any(structure_kind(record) != expected for record in selected) or min(initial, sampled, final) <= floor):
        raise ValueError("a disclosed structural controller failed its expected release or recovery")
    if setting.startswith("drawing_") and min(initial, sampled, final) <= floor:
        raise ValueError("the disclosed checked completion control failed to retain gain")
    if setting.startswith("refuse_") and (any(record is not None for record in selected) or learned["paid"]["task_commands"]):
        raise ValueError("the portfolio acted without independent payout protection")
    source = design.NativeEpisodes(family, regime, 0, "adaptive-serialization")
    try:
        for record in records.values():
            if structure_kind(record) is None:
                continue
            encoded = json.dumps(record, sort_keys=True)
            restored = restore(json.loads(encoded), source.interface)
            if json.dumps(restored.record(), sort_keys=True) != encoded:
                raise ValueError("a structural policy record did not survive serialization")
    finally:
        source.close()

    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "engineering.csv", [dict(setting=setting, lock=seal, family=family, regime=regime, draw=ENGINEERING,
              initial=initial, sampled=sampled, final=final, initial_kind=structure_kind(selected[0]),
              sampled_kind=structure_kind(selected[1]), final_kind=structure_kind(selected[2]),
              first_change=min((row["time"] for row in learned["alarms"] if switch <= row["time"] <= cutoff), default=None),
              first_repair=min((row["finish"] for row in learned["cycles"] if switch <= row["finish"] <= cutoff and "bank" in row
                                and row["proof"]["bound"] > 0), default=None), commands=learned["paid"]["task_commands"],
              spent=learned["spent"], loss=learned["paid"]["loss"])])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=SETTINGS)
    parser.add_argument("--output", type=Path, required=True)
    study(**vars(parser.parse_args()))

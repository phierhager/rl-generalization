"""Check the integrated public-response learner on previously disclosed families."""

import argparse
import json
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer.adaptive_structure_development import DESIGNS
from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.checked_command_panel import FAMILIES as CHECKED
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY
from wide_transfer.live_response_learner import ARMS
from wide_transfer.public_response_evaluation import PublicResponseEvaluation
from wide_transfer.public_response_learner import kind, restore
from wide_transfer.relative_feedback_native_panel import FAMILIES as RELATIVE
from wide_transfer.stabilizable_feedback_development import WORLDS
from wide_transfer.structured_panel import FAMILIES as STRUCTURED
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import used_actions
from wide_transfer.verify_adaptive_structure import verify


FAMILIES = {"double_pendulum": RELATIVE["double_pendulum"], "procedural_lqr": CHECKED["procedural_lqr"],
            "reacher": STRUCTURED["reacher"], **{f: DESIGNS[f].FAMILIES[f] for f in ("open_spiel_pig", "pig_unprotected")}}
LAWS = {name: ("stationary", "dynamics", "observation") for name in WORLDS} | {
    "open_spiel_pig": ("stationary", "actions"), "pig_unprotected": ("unspecified", "misdeclared")}
SETTINGS = {f"{family}-{regime}": (family, regime) for family, laws in LAWS.items() for regime in laws}
DRAWS = (1067050, 1067051, 1067052)
RUNNERS = {"portfolio": AdaptiveStructureEvaluation, "response": PublicResponseEvaluation}


def construct(family, regime, switch, seed):
    source = WORLDS[family] if family in WORLDS else DESIGNS[family].NativeEpisodes
    return source(family, regime, switch, seed)


def enforced_floor(family, _regime):
    if family == "reacher":
        return 1.0
    spec = FAMILIES[family]
    return spec.baseline if spec.qualified else None


def assessment(panel, family, regime, draw):
    seed = f"public-response-dev:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    clock = switch + Random(f"registered-clock:{seed}").randint(EARLY, RECOVERY)
    final = switch + RECOVERY
    learned, _ = panel.learn(family, regime, seed, switch, True, ARMS[1])
    tickets, records = learned["tickets"], learned["records"]
    if not FAMILIES[family].qualified and (learned["paid"]["task_commands"] or any(tickets)):
        raise ValueError("a refusal control executed a task command")
    if learned["paid"]["loss"]:
        raise ValueError("a development controller exceeded its payout protection")

    source = construct(family, regime, 0, f"check:{seed}")
    try:
        for record in records.values():
            if not kind(record):
                continue
            encoded = json.dumps(record, sort_keys=True)
            reconstructed = restore(json.loads(encoded), source.interface)
            if json.dumps(reconstructed.record(), sort_keys=True) != encoded or not used_actions(record):
                raise ValueError("a public-response controller failed serialization or lost its command support")
    finally:
        source.close()

    policies = {"initial": learned["initial"], "sampled": ticket_at(tickets, clock), "final": ticket_at(tickets, final)}
    measured = {point: panel.score(family, "stationary" if point == "initial" and FAMILIES[family].qualified else regime,
                                   seed, records.get(key))["value"] for point, key in policies.items()}
    first = learned["cycles"][0] if learned["cycles"] else {}
    detections = [event["time"] for event in learned["alarms"] if switch <= event["time"] <= final]
    repairs = [cycle["finish"] for cycle in learned["cycles"] if "bank" in cycle and switch <= cycle["start"] <= cycle["finish"] <= final
               and cycle["proof"]["bound"] > 0]
    return dict(family=family, regime=regime, draw=draw, switch=switch, clock=clock, spent=learned["spent"],
                blocked=learned["blocked"], paid_loss=learned["paid"]["loss"], task_commands=learned["paid"]["task_commands"],
                change_delay=min(detections) - switch if detections else None, repair_delay=min(repairs) - switch if repairs else None,
                fitted=first.get("response_windows", 0), additional_probes=first.get("response_probe_interactions", 0),
                offered=bool(first.get("response_offered")), response_bound=first.get("response_bound"),
                relative_supported=bool((first.get("response_comparison") or {}).get("disagreement_time")),
                **measured, **{f"{point}_response": bool(kind(records.get(key))) for point, key in policies.items()})


def study(setting, output):
    seal = verify()
    family, regime = SETTINGS[setting]
    panels = {arm: build("public-response-dev", FAMILIES, construct, LAWS.__getitem__,
                         lambda *_: (.25, 1.), enforced_floor) for arm, build in RUNNERS.items()}
    rows = [dict(arm=arm, prior_lock=seal, **assessment(panels[arm], family, regime, draw))
            for draw, arm in product(DRAWS, RUNNERS)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "engineering.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setting", required=True, choices=SETTINGS)
    parser.add_argument("--output", required=True, type=Path)
    study(**vars(parser.parse_args()))

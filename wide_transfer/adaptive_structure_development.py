"""Replay the new structural portfolio on disclosed mechanism and refusal settings."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import completion_portfolio_panel, structural_portfolio_panel, temporal_portfolio_panel
from wide_transfer.adaptive_structure_evaluation import AdaptiveStructureEvaluation
from wide_transfer.adaptive_structure_learner import structure_kind
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY
from wide_transfer.study import ticket_at


DESIGNS = {
    "open_spiel_pig": completion_portfolio_panel,
    "flat_pack": structural_portfolio_panel,
    "quadruple_tank": temporal_portfolio_panel,
    "dots_and_boxes": temporal_portfolio_panel,
    "cleaner": temporal_portfolio_panel,
    "pig_unprotected": completion_portfolio_panel,
}
ARMS = {"completion": CompletionPortfolioEvaluation, "adaptive_structure": AdaptiveStructureEvaluation}
DRAWS = range(1063500, 1063508)
ENGINEERING = 1063560
SHARDS = 4
SMOKE = {"open_spiel_pig": ("stationary", "actions", "observation"), "flat_pack": ("stationary", "actions"),
         "quadruple_tank": ("stationary",), "dots_and_boxes": ("stationary", "objective"),
         "cleaner": ("stationary",), "pig_unprotected": ("misdeclared",)}


def case(design, family, regime, draw, options):
    seed = f"adaptive-structure-dev:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    clock = switch + Random(f"registered-clock:{seed}").randint(EARLY, RECOVERY)
    for arm, evaluation in options.items():
        engine = evaluation("adaptive-structure-dev", design.FAMILIES, design.NativeEpisodes, design.regimes,
                            design.oracle_bracket, design.enforced_floor)
        learned, _ = engine.learn(family, regime, seed, switch, True)
        records, tickets = learned["records"], learned["tickets"]
        chosen = dict(initial=learned["initial"], sampled=ticket_at(tickets, clock), final=ticket_at(tickets, cutoff))
        predicted = {point: records.get(key) for point, key in chosen.items()}
        scored = {point: engine.score(family, "stationary" if point == "initial" else regime, seed, record)["value"]
                  for point, record in predicted.items()}
        events = [event for event in learned["alarms"] if switch <= event["time"] <= cutoff]
        rechecked = [item for item in learned["cycles"] if switch <= item["finish"] <= cutoff
                     and item["proof"]["bound"] > 0 and "bank" in item]
        first = learned["cycles"][0] if learned["cycles"] else {}
        available = [structure_kind(records.get(key)) for key in first.get("bank", {}).values()]
        yield dict(family=family, regime=regime, draw=draw, arm=arm, switch=switch, clock=clock,
                   initial_policy=first.get("selected"), initial_bound=first.get("proof", {}).get("bound"),
                   offered=" ".join(sorted(kind for kind in available if kind is not None)),
                   initial_kind=structure_kind(predicted["initial"]), sampled_kind=structure_kind(predicted["sampled"]),
                   final_kind=structure_kind(predicted["final"]), at_edit=ticket_at(tickets, switch - 1) is not None,
                   alarm_time=min((event["time"] for event in events), default=None),
                   proof_time=min((item["finish"] for item in rechecked), default=None),
                   initial_return=scored["initial"], sampled_return=scored["sampled"], final_return=scored["final"],
                   paid_loss=learned["paid"]["loss"], paid_commands=learned["paid"]["task_commands"])


def study(family, shard, output, smoke):
    design = DESIGNS[family]
    design.lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    regimes = SMOKE[family] if smoke else design.regimes(family)
    arms = {"adaptive_structure": AdaptiveStructureEvaluation} if smoke else ARMS
    rows = [row for draw, regime in product(draws, regimes) for row in case(design, family, regime, draw, arms)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=DESIGNS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.family, args.shard, args.output, args.smoke)

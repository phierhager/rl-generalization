"""Compare two frozen portfolios through two hidden changes in completed play."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from wide_transfer import temporal_portfolio_panel as design
from wide_transfer.completion_portfolio_evaluation import CompletionPortfolioEvaluation
from wide_transfer.completion_portfolio_learner import completion
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY
from wide_transfer.motion_portfolio_evaluation import MotionPortfolioEvaluation
from wide_transfer.study import ticket_at
from wide_transfer.verify_completion_portfolio import verify


MOTIONS = {
    "stationary": ("stationary", "stationary"),
    "mask_then_remap": ("observation", "actions"),
    "remap_then_dynamics": ("actions", "dynamics"),
    "dynamics_then_goal": ("dynamics", "objective"),
    "goal_then_mask": ("objective", "observation"),
}
ARMS = {"motion": MotionPortfolioEvaluation, "completion": CompletionPortfolioEvaluation}
FAMILY = "dots_and_boxes"
DRAWS = range(1062400, 1062408)
SHARDS = 4
ENGINEERING = 1062460


def switched_environment(family, first, second, first_clock, second_clock, seed):
    environment = design.NativeEpisodes(family, first, first_clock, seed)
    reset, step = environment.reset, environment.step

    def change():
        if environment.spent >= second_clock:
            environment.regime, environment.switch = second, second_clock

    def revised_reset():
        change()
        return reset()

    def revised_step(command):
        change()
        return step(command)

    environment.reset, environment.step = revised_reset, revised_step
    return environment


def study_case(mode, draw):
    seed = f"completion-repeat:{FAMILY}:{draw}"
    first_law, second_law = MOTIONS[mode]
    first = Random(f"first-change:{seed}").randint(*CHANGE_WINDOW)
    second = first + Random(f"second-change:{seed}").randint(2048, 4096)
    end = first + RECOVERY
    clock = Random(f"recovery-check:{seed}").randint(second + EARLY, end)

    def construct(family, regime, switch, ident):
        if ident.startswith("training:"):
            return switched_environment(family, first_law, second_law, first, second, ident)
        return design.NativeEpisodes(family, regime, switch, ident)

    for arm, evaluation in ARMS.items():
        panel = evaluation("disclosed-repeated-change", design.FAMILIES, construct, design.regimes,
                           design.oracle_bracket, design.enforced_floor)
        record, _ = panel.learn(FAMILY, first_law, seed, first, True)
        tickets = record["tickets"]
        policy, records = ticket_at(tickets, clock), record["records"]
        final = ticket_at(tickets, end)
        before = ticket_at(tickets, first)
        during = ticket_at(tickets, second)
        at_first, at_second = ([event["time"] for event in record["alarms"] if start <= event["time"] < stop]
                               for start, stop in ((first, second), (second, end)))
        before_second = [cycle for cycle in record["cycles"] if first <= cycle["finish"] < second
                         and not cycle.get("renewal") and cycle["proof"]["bound"] > 0]
        after_second = [cycle for cycle in record["cycles"] if second <= cycle["finish"] <= end
                        and not cycle.get("renewal") and cycle["proof"]["bound"] > 0]
        yield dict(family=FAMILY, regime=mode, draw=draw, arm=arm, first=first, second=second, clock=clock, cutoff=end,
                   first_live=before is not None, second_live=during is not None, clock_live=policy is not None,
                   final_live=final is not None, completion_at_first=completion(records.get(before)),
                   completion_at_second=completion(records.get(during)), completion_at_clock=completion(records.get(policy)),
                   completion_at_cutoff=completion(records.get(final)), alarm_first=min(at_first, default=None),
                   alarm_second=min(at_second, default=None), cert_first=min((c["finish"] for c in before_second), default=None),
                   cert_second=min((c["finish"] for c in after_second), default=None), paid_loss=record["paid"]["loss"],
                   before_second_value=panel.score(FAMILY, first_law, seed, records.get(during))["value"],
                   clock_value=panel.score(FAMILY, second_law, seed, records.get(policy))["value"],
                   final_value=panel.score(FAMILY, second_law, seed, records.get(final))["value"])


def study(shard, output, smoke):
    verify()
    design.lock()
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    laws = ("mask_then_remap",) if smoke else MOTIONS
    rows = [row for mode, draw in product(laws, draws) for row in study_case(mode, draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

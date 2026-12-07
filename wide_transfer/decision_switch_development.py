"""Check when a new feedback policy displaces a useful incumbent."""

import argparse
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode, select
from wide_transfer.decision_switch_audit import SwitchEvidence, compare
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.equilibrium_feedback_development import REGIMES, WORLDS
from wide_transfer.equilibrium_feedback_loop import FeedbackFit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_evaluation import ASSESSMENT_RESETS
from wide_transfer.public_readout_development import expose_public
from wide_transfer.structured_decisions import build_bank
from wide_transfer.transport_learner import CheckedTrials


DRAWS = range(1056100, 1056108)
SHARDS = 4
AUDIT = 4096
SMOKE = 1056120
FLAGS = ("offered", "previous_certified", "absolute_certified", "full_certified", "decision_certified",
         "absolute_decreases", "full_decreases", "decision_decreases")
VALUES = ("previous_value", "proposed_value", "absolute_value", "full_value", "decision_value",
          "disagreements", "episodes", "paid_losses")


def case(family, mode, draw):
    make = WORLDS[family]
    seed = f"feedback-switch:{family}:{draw}"

    def source(stage):
        environment = make(family, mode, 0, f"plant:{seed}")
        environment.task.rng.seed(f"{stage}:{seed}")
        return expose_public(environment)

    training = source("fit")
    try:
        world = CheckedTrials(training)
        interface = world.interface
        fallback, floor = interface.fallback, interface.fixed_retreat
        reference = Controller(Representation(), fallback)
        fit = FeedbackFit(interface, f"learner:{seed}", floor, enable_feedback=True)
        fit.advance(world, BUDGET.fit, BUDGET.fit)
        bank = build_bank(fit)
        if world.spent != BUDGET.fit or training.blocked:
            raise ValueError("the shared exploration left its protected budget or command catalogue")
    finally:
        training.close()

    def screen(stage, choices):
        environment = source(stage)
        try:
            selected, _ = select(CheckedTrials(environment), choices, BUDGET.screen)
            if environment.blocked:
                raise ValueError("screening executed an invalid command")
            return choices[selected]
        finally:
            environment.close()

    def certified(stage, policy):
        environment = source(stage)
        try:
            proof = normalized_audit(environment, policy, reference, AUDIT, 1, 0.0)
            if environment.blocked or any(value < floor for value in proof["returns"]):
                raise ValueError("the absolute comparison breached the protected floor or action catalogue")
            return proof["bound"] > 0
        finally:
            environment.close()

    def score(policy):
        environment = source("independent-assessment")
        try:
            world = CheckedTrials(environment)
            cap = interface.horizon + 1
            payouts = [episode(world, world.spent + cap, policy).returned for _ in range(ASSESSMENT_RESETS)]
            if environment.blocked or min(payouts) < floor:
                raise ValueError("the independent assessment breached the protected floor or action catalogue")
            return mean(payouts)
        finally:
            environment.close()

    previous = screen("ordinary-screen", {name: policy for name, policy in bank.items() if not name.startswith("equilibrium_")})
    previous_certified = certified("ordinary-gain", previous)
    previous_value = score(previous) if previous_certified else floor
    offered = bool(fit.feedback_options)
    approved = False
    proposed_value = previous_value
    evidence = SwitchEvidence(0, 0, None, None, 0)
    if offered:
        candidate = screen("feedback-screen", {name: bank[name] for name in fit.feedback_options})
        approved = certified("absolute-gain", candidate)
        proposed_value = score(candidate)
        if previous_certified:
            environment = source("randomized-contrast")
            try:
                evidence = compare(CheckedTrials(environment), previous, candidate, AUDIT, f"assignment:{seed}")
                if environment.blocked:
                    raise ValueError("the relative comparison executed an invalid command")
            finally:
                environment.close()
    full = approved and (not previous_certified or evidence.full_time is not None)
    decision = approved and (not previous_certified or evidence.disagreement_time is not None)
    result = dict(family=family, regime=mode, draw=draw, offered=offered, previous_certified=previous_certified,
                  previous_value=previous_value, proposed_value=proposed_value)
    for label, released in (("absolute", approved), ("full", full), ("decision", decision)):
        result[f"{label}_certified"] = released
        result[f"{label}_value"] = proposed_value if released else previous_value
        result[f"{label}_decreases"] = released and proposed_value < previous_value - 1e-12
    return dict(result, **vars(evidence))


def study(family, shard, output, smoke):
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    modes = ("stationary",) if smoke else REGIMES
    rows = [case(family, mode, draw) for draw, mode in product(draws, modes)]
    cells = []
    for mode in modes:
        group = [row for row in rows if row["regime"] == mode]
        cells.append(dict(family=family, regime=mode, draws=len(group),
                          **{field: sum(row[field] for row in group) for field in FLAGS},
                          **{field: mean(row[field] for row in group) for field in VALUES}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "decision-switch.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

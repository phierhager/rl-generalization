"""Test whether checked assignment proposals fit the shared feedback learner and monitor."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import certified_feedback_switch_loop as relative
from wide_transfer.assignment_repair_development import RecordedAssignment, WORLDS as ASSIGNMENT_WORLDS
from wide_transfer.assignment_structure_development import complete, fit_constraints, fit_layout, read, records, supported_labels
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_feedback_loop import FeedbackFit, restore as restore_feedback
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import RESETS, expose_public
from wide_transfer.relative_feedback_native_panel import NativeEpisodes
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials


WORLDS = dict(ASSIGNMENT_WORLDS, double_pendulum=NativeEpisodes)
ARMS = ("shared_bank", "assignment", "competing_assignments")
DRAWS = range(1058400, 1058408)
SHARDS = 4
SMOKE = 1058460


class DiverseAssignment(RecordedAssignment):
    def action(self, context, remaining, abort=False):
        values = read(context[0])
        if abort or remaining <= 1 or values is None:
            return self.fallback
        observed = self.layout.board(values)
        if observed is None or (observed != self.layout.blank).all():
            return self.fallback
        state = [self.lookup.get(symbol, -1) for symbol in observed]
        target = state.index(-1)
        graph = self.constraints.graph(values, len(state))
        available = supported_labels(len(self.actions), state, np.flatnonzero(graph[target]))
        for choice in sorted(available, key=state.count):
            proposed = state.copy()
            proposed[target] = choice
            if complete(proposed, graph, len(self.actions)) is not None:
                return self.actions[choice]
        return self.fallback

    def record(self):
        return dict(super().record(), diverse_assignment=True)


class AssignmentBank(FeedbackFit):
    def __init__(self, interface, seed, baseline, enable_feedback, method):
        super().__init__(interface, seed, baseline, enable_feedback)
        self.envelope = interface
        self.method = method

    def bank(self):
        bank = super().bank()
        bank.update(whole_assignment=bank["compact"], diverse_assignment=bank["compact"])
        if self.method == "shared_bank":
            return bank
        interface = self.envelope
        actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
        evidence = records(self.trials, actions, interface.fixed_retreat)
        layout = fit_layout(evidence, np.asarray(actions)) if evidence else None
        if layout is None or (constraints := fit_constraints(evidence, layout[0])) is None:
            return bank
        args = (layout[0], constraints[0], actions, interface.fallback, interface.horizon)
        bank["whole_assignment"] = RecordedAssignment(*args)
        if self.method == "competing_assignments":
            bank["diverse_assignment"] = DiverseAssignment(*args)
        return bank


def assignment(record):
    return bool(record and "assignment_structure" in record.get("deadline", {}))


def assessment(make, family, mode, seed, record):
    environment = expose_public(make(family, mode, 0, f"evaluation:{seed}"))
    try:
        world = CheckedTrials(environment)
        if record is None:
            return world.interface.fixed_retreat
        horizon = world.interface.horizon
        if assignment(record):
            policy_type = DiverseAssignment if record["deadline"].get("diverse_assignment") else RecordedAssignment
            policy = DeadlineController(policy_type.from_record(record["deadline"], horizon))
        else:
            policy = restore_feedback(record, horizon)
        values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(RESETS)]
        if environment.blocked:
            raise ValueError("the integrated portfolio used a command outside the protected assessment interface")
        return mean(values)
    finally:
        environment.close()


def compare(family, mode, draw, pure=False):
    make = WORLDS[family]
    seed = f"assignment-portfolio:{family}:{draw}"
    switch = 0 if pure else Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY if not pure else TOTAL - 1
    clock = switch + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY) if not pure else cutoff
    for arm in ARMS:
        environment = make(family, mode, switch, f"training:{seed}")
        ledger = PayoffObserver(environment)

        def bank(interface, model_seed, floor, enable_feedback):
            return AssignmentBank(interface, model_seed, floor, enable_feedback, arm)

        try:
            with patch.object(relative, "FeedbackFit", side_effect=bank):
                observed = relative.run(environment, f"learner:{seed}", environment.interface.early_exit_floor)
            if observed["spent"] != TOTAL or observed["blocked"]:
                raise ValueError("the integrated portfolio violated the original protected budget")
        finally:
            environment.close()

        records_by_key, tickets = observed["records"], observed["tickets"]
        initial, sampled, final = observed["initial"], ticket_at(tickets, clock), ticket_at(tickets, cutoff)

        @cache
        def payout(key, law):
            return assessment(make, family, law, seed, records_by_key.get(key))

        def release(key):
            return assignment(records_by_key.get(key))
        reported = set(observed["cycles"][0].get("bank", {}).values()) if observed["cycles"] else set()
        alarms = [a for a in observed["alarms"] if switch < a["time"] <= switch + EARLY]
        fresh = [c for c in observed["cycles"] if c.get("fresh_feedback") and switch < c["finish"] <= cutoff]
        yield dict(family=family, regime=mode, draw=draw, arm=arm, pure=pure, edit=switch, clock=clock,
                   assignment_offered=any(release(key) for key in reported), certified=initial is not None,
                   learned_assignment=release(initial), clock_assignment=release(sampled), final_assignment=release(final),
                   varied_final=bool(final and records_by_key[final].get("deadline", {}).get("diverse_assignment")),
                   early_alarm=bool(alarms), fresh_certificate=any(c["proof"]["bound"] > 0 for c in fresh),
                   paid_loss=any(payment.reward < ledger.floor for payment in ledger.paid),
                   initial_return=payout(initial, mode if pure else "stationary"), clock_return=payout(sampled, mode), final_return=payout(final, mode))


def study(family, shard, output, smoke):
    mode_draws = (("objective", SMOKE),) if smoke else product(REGIMES, DRAWS[shard::SHARDS])
    rows = [r for mode, draw in mode_draws for r in compare(family, mode, draw, pure=smoke)]
    modes = ("objective",) if smoke else REGIMES
    flags = ("assignment_offered", "certified", "learned_assignment", "clock_assignment", "final_assignment",
             "varied_final", "early_alarm", "fresh_certificate", "paid_loss")
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{key: sum(r[key] for r in group) for key in flags},
                          **{key: mean(r[key] for r in group) for key in ("initial_return", "clock_return", "final_return")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "assignment-portfolio.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

"""Compare cold refitting with retaining checked layout evidence after a hidden edit."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.conjunctive_exploration_development import Routed, learn_rules
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy, save
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.panel import REGIMES
from wide_transfer.public_readout_development import expose_public
from wide_transfer.raster_effects import choose_raster
from wide_transfer.raster_effects_development import examples
from wide_transfer.raster_transport import GuardedCoverage, restore, transport
from wide_transfer.study import ticket_at
from wide_transfer.temporal_portfolio_panel import NativeEpisodes, lock
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.typed_portfolio import PortfolioFit


FAMILY = "cleaner"
ARMS = ("withdraw_only", "cold_refit", "retain_layout", "retain_early")
DRAWS = range(1060700, 1060708)
SHARDS = 4
SMOKE = 1060760
REPAIR_FIT = 4096
EARLY_FITS = (1024, 2048, REPAIR_FIT)
EARLY_AUDIT = 512
RESETS = 48


def collect(world, seed, limit):
    interface = world.interface
    actions = tuple(action for action in interface.protected if action != interface.fallback)
    floor = interface.fixed_retreat
    fit = PortfolioFit(interface, seed, floor)
    start = world.spent
    shared = (start + limit) // 2
    fit.advance(world, shared, shared - start)
    rules = learn_rules(fit.trials, actions, floor)
    routed = Routed(world, rules, actions, "conjunctions", seed)
    fit.advance(routed, limit, limit - shared)
    return actions, examples(fit.trials, floor)


def repair_options(world, seed, arm, layout, end):
    if arm != "retain_early":
        actions, current = collect(world, seed, world.spent + REPAIR_FIT)
        if arm == "cold_refit":
            yield choose_raster(*current, use_terminal=True), 0, False, end
        else:
            yield *transport(layout, *current, actions), end
        return

    interface = world.interface
    actions = tuple(action for action in interface.protected if action != interface.fallback)
    floor = interface.fixed_retreat
    fit = PortfolioFit(interface, seed, floor)
    spent = EARLY_FITS[0] // 2
    fit.advance(world, world.spent + spent, spent)
    rules = learn_rules(fit.trials, actions, floor)
    routed = Routed(world, rules, actions, "conjunctions", seed)
    for target in EARLY_FITS:
        extra = target - spent
        if world.spent + extra + 256 > end:
            break
        fit.advance(routed, world.spent + extra, extra)
        spent = target
        current = examples(fit.trials, floor)
        audit_end = end if target == REPAIR_FIT else min(end, world.spent + EARLY_AUDIT)
        yield *transport(layout, *current, actions), audit_end


def run(native, seed, arm):
    interface, ledger = native.interface, PayoffObserver(native)
    reference = Controller(Representation(), interface.fallback)
    world = CheckedTrials(native)
    result = dict(initial=None, records={}, alarms=[], cycles=[], tickets=[], repaired=None, repaired_at=None,
                  fit_end=None, matched=False, identified=0)
    try:
        _, training = collect(world, f"initial:{seed}", BUDGET.fit)
        initial = choose_raster(*training, use_terminal=True)
        if initial is not None:
            candidate = DeadlineController(GuardedCoverage(initial, interface))
            proof = normalized_audit(native, candidate, reference, BUDGET.initial, 1, 0.)
            if proof["bound"] > 0:
                key = result["initial"] = save(result, candidate)
                attempt, event = deploy(world, candidate, proof, key, result, TOTAL, None, ATTEMPT_OFFSET)
                repair_until = min(TOTAL, world.spent + BUDGET.repair_total)
                if arm != "withdraw_only" and event is not None and repair_until - world.spent >= REPAIR_FIT + 256:
                    for refreshed, identified, matched, end in repair_options(world, f"repair:{seed}", arm, initial, repair_until):
                        result.update(fit_end=world.spent, identified=identified, matched=matched)
                        if refreshed is None:
                            continue
                        proposed = DeadlineController(GuardedCoverage(refreshed, interface))
                        attempt += 1
                        check = normalized_audit(native, proposed, reference, end, attempt, 0.)
                        if check["bound"] > 0:
                            updated = result["repaired"] = save(result, proposed)
                            result["repaired_at"] = world.spent
                            deploy(world, proposed, check, updated, result, TOTAL, None, attempt)
                            break
    except EnvelopeBreach:
        result["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
    while world.spent < TOTAL:
        episode(native, TOTAL, reference)
    if native.blocked or world.spent != TOTAL:
        raise ValueError("the layout transport comparison exceeded the protected budget")
    result["paid_loss"] = any(p.reward < ledger.floor for p in ledger.paid)
    return result


def case(mode, draw):
    seed = f"raster-recovery:{FAMILY}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = switch + RECOVERY
    clock = switch + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    first = None
    for arm in ARMS:
        native = expose_public(NativeEpisodes(FAMILY, mode, switch, f"training:{seed}"))
        try:
            result = run(native, seed, arm)
            floor = native.interface.fixed_retreat
        finally:
            native.close()
        initial, alarms, tickets = (result[k] for k in ("initial", "alarms", "tickets"))
        event = alarms[0] if alarms else None
        same = initial, event
        if first is None:
            first = same
        elif first != same:
            raise ValueError("the repair comparisons did not share their fit, release, and first alarm")

        @cache
        def payout(key, regime):
            if key is None:
                return floor
            assessment = expose_public(NativeEpisodes(FAMILY, regime, 0, f"evaluation:{seed}"))
            try:
                world = CheckedTrials(assessment)
                policy = restore(result["records"][key], assessment.interface)
                values = [episode(world, world.spent + world.interface.horizon + 1, policy).returned for _ in range(RESETS)]
                if assessment.blocked:
                    raise ValueError("the restored controller left the protected catalogue")
                return mean(values)
            finally:
                assessment.close()

        live, final = ticket_at(tickets, clock), ticket_at(tickets, cutoff)
        yield dict(family=FAMILY, regime=mode, arm=arm, draw=draw, switch=switch, clock=clock,
                   detected=event["time"] if event else None, stage=event["stage"] if event else None,
                   timely=bool(event and mode != "stationary" and switch < event["time"] <= switch + EARLY),
                   active_at_edit=ticket_at(tickets, switch - 1) is not None, first_value=payout(initial, "stationary"),
                   clock_value=payout(live, mode), final_value=payout(final, mode), clock_active=live is not None,
                   final_active=final is not None, fit_end=result["fit_end"], repaired_at=result["repaired_at"],
                   repaired=result["repaired"] is not None, matched=result["matched"], identified=result["identified"],
                   paid_loss=result["paid_loss"])


def study(shard, output, smoke):
    lock()
    modes = ("actions",) if smoke else REGIMES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, regime in product(draws, modes) for row in case(regime, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [row for row in rows if row["regime"] == mode and row["arm"] == arm]
        cells.append(dict(family=FAMILY, regime=mode, arm=arm, draws=len(group),
                          **{k: sum(row[k] for row in group) for k in
                             ("timely", "active_at_edit", "clock_active", "final_active", "repaired", "matched", "paid_loss")},
                          **{k: mean(row[k] for row in group) for k in ("first_value", "clock_value", "final_value", "identified")}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "raster-repair.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

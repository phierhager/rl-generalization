"""Test live revalidation of a factorized controller after an arbitrary edit."""

import argparse
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.continual_evaluation import EARLY, RECOVERY
from wide_transfer.copied_effect_pair_holdout import FAMILY, collect, learn
from wide_transfer.copied_effects_development import REGIMES, WORLDS, macros, stage
from wide_transfer.core import episode
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_writes import GuardedWrites, rebind
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy, save
from wide_transfer.motion_portfolio_learner import certify
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials


ARMS = ("withdraw", "recheck_writes")
DRAWS = range(1063300, 1063308)
ENGINEERING, SHARDS = 1063360, 4


def score(make, regime, seed, record):
    source = expose_public(make(FAMILY, regime, 0, f"assessment:{seed}"))
    try:
        world = CheckedTrials(source)
        if record is None:
            return world.interface.fixed_retreat
        restored = GuardedWrites.restore(record["deadline"])
        cap = world.interface.horizon + 1
        return mean(episode(world, world.spent + cap, restored).returned for _ in range(32))
    finally:
        source.close()


def run(regime, seed, model, make, switch, clock, arm):
    source = expose_public(make(FAMILY, regime, switch, f"live:{seed}"))
    ledger = PayoffObserver(source)
    try:
        world = CheckedTrials(source)
        interface = world.interface
        cutoff = switch + RECOVERY
        end = cutoff + 1
        learned = dict(records={}, alarms=[], cycles=[], tickets=[])
        reference = Controller(Representation(), interface.fallback)
        initial = repair = None
        checked = audit_interactions = 0
        events = []
        if model is not None:
            actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
            candidate = DeadlineController(GuardedWrites(model, interface.fallback))
            candidate = GuardedWrites.restore(candidate.record()["deadline"])
            approval = certify(world, candidate, reference, 1536, 1)
            audit_interactions = world.spent
            if approval["bound"] > 0:
                initial = world.spent
                proof_id = save(learned, candidate)
                attempt, alarm = deploy(world, candidate, approval, proof_id, learned, end, None, ATTEMPT_OFFSET)
                events = [alarm] if alarm is not None else []
                if arm == "recheck_writes" and alarm is not None:
                    repaired, checked = rebind(world, candidate, actions, min(end, world.spent + 2048))
                    if repaired is not None:
                        approval = certify(world, repaired, reference, min(end, world.spent + 1536), attempt + 1)
                        if approval["bound"] > 0:
                            repair = world.spent
                            proof_id = save(learned, repaired)
                            deploy(world, repaired, approval, proof_id, learned, end, None, attempt + 1)
        while world.spent < end:
            episode(world, end, reference)
        if source.blocked or world.spent != end:
            raise ValueError("the write repair left its protected budget or command envelope")
        at_clock = ticket_at(learned["tickets"], clock)
        at_cutoff = ticket_at(learned["tickets"], cutoff)
        return dict(initial=initial, repair=repair, at_edit=ticket_at(learned["tickets"], switch - 1) is not None,
                    alarm=events[0]["time"] if events else None, alarm_stage=events[0]["stage"] if events else None,
                    rechecked_commands=checked, initial_audit_interactions=audit_interactions,
                    clock_score=score(make, regime, seed, learned["records"].get(at_clock)),
                    cutoff_score=score(make, regime, seed, learned["records"].get(at_cutoff)),
                    paid_loss=any(item.reward < ledger.floor for item in ledger.paid))
    finally:
        source.close()


def case(draw, regimes):
    seed = f"guarded-writes:{FAMILY}:{draw}"
    _, groups, fitting_loss = collect("stationary", f"initial:{seed}")
    phase = stage([group for index, group in enumerate(groups) if index % 3 != 2])
    model = learn(macros(groups, *phase), phase) if phase else None
    switch = Random(f"write-change:{seed}").randint(4097, 6143)
    clock = switch + Random(f"write-checkpoint:{seed}").randint(EARLY, RECOVERY)
    for regime, arm in product(regimes, ARMS):
        metrics = run(regime, seed, model, WORLDS[FAMILY], switch, clock, arm)
        yield dict(family=FAMILY, regime=regime, draw=draw, arm=arm, offered=model is not None, switch=switch, clock=clock,
                   fitting_loss=fitting_loss, **metrics)


def study(shard, output, smoke):
    draws = (ENGINEERING,) if smoke else DRAWS[shard::SHARDS]
    modes = ("actions",) if smoke else REGIMES
    rows = [row for draw in draws for row in case(draw, modes)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    study(args.shard, args.output, args.smoke)

"""Trigger protected action repair with an alarm learned from public response evidence."""

import argparse
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np
from scipy.optimize import linear_sum_assignment

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.alarm_recertification_development import retain_certification
from wide_transfer.bank_headroom_study import PANELS, sealed_draws
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.protected_monitor_development import EDIT, LAUNCH, TIMELY, calibrate, sample
from wide_transfer.public_readout_development import expose_public
from wide_transfer.replanning_fit import restore
from wide_transfer.sequential_ranks import SequentialRanks
from wide_transfer.transport_learner import CheckedTrials, Translated


ARMS = ("reset_or_return", "reset_or_response")
OFFSETS = (1, 9, 17, 25)
REPAIR_BATCHES = 8
SCREEN = 1024
CHECKPOINT = LAUNCH + BUDGET.renew
RESETS = 24


def assignment(model, actions, batches):
    records = [transition for batch in batches for transition in batch.responses]
    if not records or set(model.responses) != set(actions):
        return None
    selected, design, realized = model.unpack(records)
    common_error = realized - design @ model.shared
    costs = np.empty((len(actions), len(actions)))
    for index, new in enumerate(actions):
        use = selected == new
        if use.sum() < 3:
            return None
        for previous, old in enumerate(actions):
            costs[index, previous] = np.abs(common_error[use] - design[use] @ model.responses[old]).mean()
    rows, columns = linear_sum_assignment(costs)
    planned, identity = costs[rows, columns], costs.diagonal()
    if not np.all(planned <= identity + 1e-9) or sum(planned) >= sum(identity) - 1e-9:
        return None
    return {actions[old]: actions[new] for new, old in zip(rows, columns, strict=True)}


def observe_alarm(world, model, baseline, actions, cap, seed, arm):
    indices = (0, 3) if arm == "reset_or_return" else (0, 2)
    watchers = [SequentialRanks(f"alarm-{index}:{seed}", [row[index] for row in baseline]) for index in indices]
    generator = Random(f"pulses-testing:{seed}")
    while world.spent + cap <= LAUNCH:
        scores = model.score(sample(world, actions, generator, world.spent + cap))
        beliefs = [monitor.observe(scores[index]) for index, monitor in zip(indices, watchers, strict=True)]
        if max(beliefs) >= 40:
            return world.spent
    return None


def diagnose(family, row):
    panel = PANELS[family].PANEL
    draw = row["draw"]
    horizon, floor = panel.families[family].horizon, panel.families[family].baseline
    initial = row["learner"]["initial"]
    seed = f"protected-repair:{family}:{draw}"
    switch = Random(f"edit:{seed}").randint(*EDIT)

    def source(regime, stage, clock=0, pure=False):
        environment = panel.construct(family, regime, 0 if pure else switch, f"repair-{stage}:{panel.namespace}:{family}:{draw}")
        environment.spent = clock
        return expose_public(environment) if environment.interface.features else environment

    if initial is None:
        for regime in REGIMES:
            for arm in ARMS:
                yield dict(family=family, regime=regime, draw=draw, arm=arm, eligible=False, switch=switch,
                           alarm=None, early=False, false_alarm=False, mapped=False, selected="retreat", calibration_cost=0,
                           certified=False, active=False, released=floor, spent=0)
        return

    old = row["learner"]["records"][initial]
    reference = DeadlineController(Controller(Representation(), FALLBACK))
    training = source("stationary", "calibration")
    try:
        model, baseline, actions, cap = calibrate(CheckedTrials(training), seed)
        calibration_cost = training.spent
        if training.blocked:
            raise ValueError("monitor calibration left the protected interface")
    finally:
        training.close()

    for regime in REGIMES:
        for arm in ARMS:
            environment = source(regime, "timeline")
            mapping, choice, certified, active, value = None, "retreat", False, False, floor
            try:
                world = CheckedTrials(environment)
                alarm = observe_alarm(world, model, baseline, actions, cap, seed, arm)
                spent = world.spent
                if environment.blocked:
                    raise ValueError("protected relocation used a prohibited command")
            finally:
                environment.close()
            if alarm is not None:
                probes = source(regime, "recheck", spent)
                try:
                    world = CheckedTrials(probes)
                    rng = Random(f"mapping:{seed}")
                    batches = [sample(world, actions, rng, world.spent + cap)
                               for _ in range(min(REPAIR_BATCHES, (CHECKPOINT - world.spent) // cap))]
                    if len(batches) == REPAIR_BATCHES:
                        discovery = assignment(model, actions, batches[::2])
                        check = assignment(model, actions, batches[1::2])
                        if discovery == check:
                            mapping = discovery
                    spent = world.spent
                    if probes.blocked:
                        raise ValueError("mapping checks left the protected interface")
                finally:
                    probes.close()

                incumbent = restore(old, horizon)
                policies = {"original": incumbent}
                choice = "original"
                if mapping and isinstance(incumbent, DeadlineController):
                    policies["translated"] = DeadlineController(Translated(incumbent.base, mapping))
                    chosen_world = source(regime, "screen", spent)
                    try:
                        choice, _ = select(CheckedTrials(chosen_world), policies, min(CHECKPOINT, spent + SCREEN))
                        spent = chosen_world.spent
                        if chosen_world.blocked:
                            raise ValueError("repair screening used a prohibited command")
                    finally:
                        chosen_world.close()
                candidate = policies[choice]
                audit = source(regime, "audit", spent)
                try:
                    proof = normalized_audit(audit, candidate, reference, min(CHECKPOINT, spent + BUDGET.renew), 1, 0.0)
                    certified = proof["bound"] > 0 and audit.spent < CHECKPOINT
                    spent = audit.spent
                    if audit.blocked:
                        raise ValueError("repair audit used a prohibited command")
                finally:
                    audit.close()
                if certified:
                    testing = source(regime, "renewal", spent)
                    try:
                        active, _ = retain_certification(testing, candidate, proof, CHECKPOINT)
                        spent = testing.spent
                        if testing.blocked:
                            raise ValueError("repair renewal used a prohibited command")
                    finally:
                        testing.close()
                    if active:
                        assessment = source(regime, "assessment", pure=True)
                        try:
                            world = CheckedTrials(assessment)
                            value = mean(episode(world, world.spent + horizon + 1, candidate).returned for _ in range(RESETS))
                            if assessment.blocked:
                                raise ValueError("repaired controller used a prohibited command")
                        finally:
                            assessment.close()
            after = alarm is not None and regime != "stationary" and alarm > switch
            yield dict(family=family, regime=regime, draw=draw, arm=arm, eligible=True, switch=switch,
                       alarm=alarm, early=after and alarm - switch <= TIMELY, false_alarm=alarm is not None and not after,
                       mapped=mapping is not None, selected=choice, calibration_cost=calibration_cost,
                       certified=certified, active=active, released=value, spent=spent)


def study(family, directory, output):
    rows = [row for initial in sealed_draws(family, directory, OFFSETS) if initial["regime"] == "stationary"
            for row in diagnose(family, initial)]
    rows.sort(key=lambda row: (REGIMES.index(row["regime"]), row["draw"], ARMS.index(row["arm"])))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    cells = []
    for regime in REGIMES:
        for arm in ARMS:
            group = [r for r in rows if (r["regime"], r["arm"]) == (regime, arm)]
            cells.append(dict(family=family, regime=regime, arm=arm, draws=len(group),
                              translated=sum(r["selected"] == "translated" for r in group),
                              **{field: sum(r[field] for r in group) for field in
                                 ("eligible", "early", "false_alarm", "mapped", "certified", "active")},
                              **{field: mean(r[field] for r in group) for field in ("calibration_cost", "released", "spent")}))
    write_csv(output / "observed-repair.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=PANELS, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.family, args.input, args.output)

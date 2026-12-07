"""Compare cold discovery with repair of a previously checked assignment model."""

import argparse
from functools import cache
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.assignment_structure_development import (
    MINIMUM, REGIMES, AssignmentPolicy, Constraints, Layout, fit_constraints, fit_layout, graph_accuracy, read, records, write_labels,
)
from wide_transfer.assignment_structure_development import WORLDS as ASSIGNMENT_WORLDS
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import episode, select
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.equilibrium_recalibration_development import InterleavedMonitor, schedule_second_edit
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import ARMS as MONITORS, ATTEMPT_OFFSET, Monitor, deploy, save
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.protected_monitor_development import CALIBRATION_BATCHES, TRAIN_BATCHES, actions_to_probe
from wide_transfer.public_readout_development import RESETS, expose_public
from wide_transfer.replanning_fit import ReplanningFit, restore as restore_ordinary
from wide_transfer.spatial_fit import ContextPulse
from wide_transfer.structured_decisions import build_bank, learn_trial
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach


WORLDS = {name: ASSIGNMENT_WORLDS[name] for name in ("sudoku", "graph_coloring", "ball_in_cup")}
MODES = (*REGIMES, "observation_then_actions")
ARMS = ("cold", "selective", "balanced", "coverage")
DRAWS = range(1057800, 1057808)
SHARDS = 4
SMOKE = 1057860
MIN_AUDIT = 768


class RecordedAssignment(AssignmentPolicy):
    def __init__(self, layout, constraints, actions, fallback, horizon):
        super().__init__(layout, constraints, actions, fallback, horizon, exhaustive=True, permutation=None)

    def record(self):
        linked = None if self.constraints.static is None else self.constraints.static.astype(int).tolist()
        data = dict(slots=self.layout.slots.tolist(), blank=self.layout.blank, labels=self.layout.labels.tolist(),
                    offset=self.constraints.offset, graph=linked, actions=list(self.actions))
        return dict(assignment_structure=data, fallback=self.fallback, rows=[])

    @classmethod
    def from_record(cls, record, horizon):
        data = record["assignment_structure"]
        graph = None if data["graph"] is None else np.asarray(data["graph"], dtype=bool)
        layout = Layout(np.asarray(data["slots"], dtype=int), data["blank"], np.asarray(data["labels"], dtype=int))
        return cls(layout, Constraints(graph, data["offset"]), tuple(data["actions"]), record["fallback"], horizon)


def restore(record, horizon):
    if record.get("deadline", {}).get("assignment_structure") is not None:
        return DeadlineController(RecordedAssignment.from_record(record["deadline"], horizon))
    return restore_ordinary(record, horizon)


def update_mapping(groups, layout, actions):
    first = groups[0]
    rows, values, correct_slot = write_labels(first, layout.slots, layout.blank)
    counts = np.zeros((len(actions), len(actions)), dtype=int)
    for command, value in zip(first.commands[rows[correct_slot]], values[correct_slot], strict=True):
        if value in actions:
            counts[command, actions.index(value)] += 1
    meaning = counts.argmax(axis=1)
    if len(set(meaning)) != len(actions) or (counts.max(axis=1) < 3).any():
        return None
    mapping = np.asarray(actions)[meaning]
    proposed = Layout(layout.slots, layout.blank, mapping)
    alphabet = (*mapping, layout.blank)
    for data in groups:
        if not np.isin(data.before[:, layout.slots], alphabet).all():
            return None
        index, observed, writes = write_labels(data, layout.slots, layout.blank)
        matched = writes & (mapping[data.commands[index]] == observed)
        checks = np.bincount(data.commands[index[matched]], minlength=len(actions))
        if len(index) < 2 * MINIMUM or matched.mean() < .80 or (checks < 2).any():
            return None
    return proposed


def proposals(world, evidence, arm, incumbent):
    interface = world.interface
    actions = tuple(sorted((set(interface.protected) & set(interface.deployment)) - {interface.fallback}))
    groups = records(evidence, actions, interface.fixed_retreat)
    if not groups:
        return None, "unidentified"
    if arm != "cold" and incumbent is not None:
        if (layout := update_mapping(groups, incumbent.layout, actions)) is not None:
            accuracy = [graph_accuracy(layout, incumbent.constraints, fold) for fold in groups]
            if all(score is not None and score >= .70 for score in accuracy):
                origin = "rebound" if not np.array_equal(incumbent.layout.labels, layout.labels) else "revalidated"
                return DeadlineController(RecordedAssignment(layout, incumbent.constraints, actions, interface.fallback,
                                                              interface.horizon)), origin

    learned = fit_layout(groups, np.asarray(actions))
    if learned is not None and (constraints := fit_constraints(groups, learned[0])) is not None:
        return DeadlineController(RecordedAssignment(learned[0], constraints[0], actions, interface.fallback,
                                                      interface.horizon)), "cold"
    return None, "unidentified"


def action_probes(world, fit, incumbent, budget, seed, target_coverage):
    start = world.spent
    cap = start + 3 * budget // 4
    interface = world.interface
    actions, fallback = incumbent.actions, interface.fallback
    rng = Random(f"balanced-assignment-probes:{seed}")
    deck, trials = [], 0
    counts = [{action: 0 for action in actions} for _ in range(3)]
    attempts = [{action: 0 for action in actions} for _ in range(3)]
    while world.spent + 5 <= cap:
        fold = len(fit.trials) % 3
        if target_coverage:
            command = min(actions, key=lambda action: (counts[fold][action], attempts[fold][action], action))
            attempts[fold][command] += 1
        else:
            if not deck:
                deck = list(actions)
                rng.shuffle(deck)
            command = deck.pop()
        prefix = rng.choices(actions, k=rng.randrange(min(interface.horizon - 2, 2) + 1))
        path = (*prefix, command)
        trial = episode(world, cap, ContextPulse(path, interface.horizon, fallback))
        if target_coverage:
            before = read(trial.observation)
            for _, executed, result in trial.trace:
                after = read(result.observation)
                if executed in counts[fold] and before is not None and after is not None and (
                        not result.done or result.reward > interface.fixed_retreat):
                    changed = before[incumbent.layout.slots] != after[incumbent.layout.slots]
                    counts[fold][executed] += int(changed.sum() == 1)
                before = after
        learn_trial(fit, trial, fallback)
        trials += 1
    return trials, world.spent - start


def choose(world, reference, learned, seed, deadline, fit_budget, attempt, arm, incumbent=None):
    start = world.spent
    interface = world.interface
    fit = ReplanningFit(interface, f"fit:{seed}", interface.fixed_retreat, previous={}, archives={})
    probes, spent = (action_probes(world, fit, incumbent, fit_budget, seed, target_coverage=arm == "coverage")
                     if arm in ("balanced", "coverage") and incumbent is not None else (0, 0))
    fit.advance(world, start + fit_budget, fit_budget - spent)
    assignment, source = proposals(world, fit.trials, arm, incumbent)
    bank = build_bank(fit)
    bank["assignment"] = assignment if assignment is not None else bank["compact"]
    screen = min(deadline - MIN_AUDIT, world.spent + BUDGET.screen)
    choice, scores = select(world, bank, screen)
    candidate = bank[choice]
    proof = normalized_audit(world.environment, candidate, reference, deadline, attempt + 1, 0.0)
    if proof["reason"] == "unverified_envelope" and proof["alarm"] is not None:
        raise EnvelopeBreach
    key = save(learned, candidate)
    learned["cycles"].append(dict(start=start, fit_ready=start + fit_budget, finish=world.spent, policy=key, selected=choice, proof=proof, screen=scores,
                                  initial=start == 0, assignment=choice == "assignment" and assignment is not None,
                                  source=source, probes=probes, probe_cost=spent,
                                  found=sum(trial.returned > interface.fixed_retreat for trial in fit.trials)))
    released = (candidate, proof, key) if proof["bound"] > 0 else None
    return released, attempt + 1


def run(environment, seed, arm):
    interface = environment.interface
    if not interface.can_preserve_retreat or not interface.features:
        raise ValueError("assignment repair requires protected public observations")
    horizon = interface.horizon
    world = CheckedTrials(expose_public(environment))
    reference = Controller(Representation(), interface.fallback)
    reserved = 5 * len(actions_to_probe(interface)) * (TRAIN_BATCHES + CALIBRATION_BATCHES)
    learned = dict(initial=None, records={}, cycles=[], alarms=[], tickets=[])
    try:
        released, _ = choose(world, reference, learned, f"initial:{seed}", BUDGET.initial - reserved, BUDGET.fit, 0, "cold")
        if released is not None:
            learned["initial"] = released[2]
            monitor = Monitor.fit(world, seed, MONITORS[1])
            while world.spent < BUDGET.initial:
                episode(world, BUDGET.initial, reference)
            attempt = ATTEMPT_OFFSET
            while released is not None:
                attempt, alarm = deploy(world, *released, learned, TOTAL, monitor, attempt)
                end = min(TOTAL, world.spent + BUDGET.repair_total)
                if alarm is None or end - world.spent < BUDGET.repair_fit + MIN_AUDIT + horizon + 1:
                    break
                base = released[0].base
                incumbent = base if isinstance(base, RecordedAssignment) else None
                repair_seed = f"repair:{seed}:{attempt}"
                released, attempt = choose(world, reference, learned, repair_seed, end, BUDGET.repair_fit, attempt, arm, incumbent)
                if released is not None:
                    monitor = InterleavedMonitor(world, repair_seed, MONITORS[1], {})
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, reward_only=False, stage="envelope"))
    while world.spent < TOTAL:
        episode(environment, TOTAL, reference)
    if world.spent != TOTAL or environment.blocked:
        raise ValueError("assignment repair used an invalid command or interaction budget")
    return learned


def assessment(make, family, mode, seed, record):
    environment = expose_public(make(family, mode, 0, f"evaluation:{seed}"))
    try:
        if record is None:
            return environment.interface.fixed_retreat
        world = CheckedTrials(environment)
        horizon = world.interface.horizon
        policy = restore(record, horizon)
        first = policy.record()
        if first != record:
            raise ValueError("the selected policy did not round-trip through its recorded evidence")
        values = [episode(world, world.spent + horizon + 1, policy).returned for _ in range(RESETS)]
        if environment.blocked:
            raise ValueError("a scored assignment policy left the protected catalogue")
        return mean(values)
    finally:
        environment.close()


def compare(family, mode, draw):
    make = WORLDS[family]
    seed = f"assignment-repair:{family}:{draw}"
    edit = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    cutoff = edit + RECOVERY
    clock = edit + Random(f"independent-clock:{seed}").randint(EARLY, RECOVERY)
    repeated = mode == "observation_then_actions"
    base_mode = "observation" if repeated else mode
    second = edit + Random(f"second-edit:{seed}").randint(2500, 6000) if repeated else None
    shared = None
    for arm in ARMS:
        environment = make(family, base_mode, edit, f"training:{seed}")
        if repeated:
            schedule_second_edit(environment, second)
        ledger = PayoffObserver(environment)
        try:
            learned = run(environment, f"learner:{seed}", arm)
        finally:
            environment.close()
        initial = [c for c in learned["cycles"] if c.get("initial")]
        identity = (learned["initial"], initial)
        if shared is not None and shared != identity:
            raise ValueError("the repair methods diverged during the common initial fit and audit")
        shared = identity
        alarms, cycles, tickets = (learned[field] for field in ("alarms", "cycles", "tickets"))
        repairs = [c for c in cycles if edit < c["start"] <= cutoff and "source" in c]
        ready = [c for c in repairs if c["fit_ready"] <= cutoff]
        live = sum(max(0, min(cutoff, ticket["end"]) - max(edit, ticket["start"])) for ticket in tickets)

        @cache
        def score(pure_law, key):
            return assessment(make, family, pure_law, seed, learned["records"].get(key))

        at_clock, at_cutoff = ticket_at(tickets, clock), ticket_at(tickets, cutoff)
        first_alarm = next((a["time"] for a in alarms if edit < a["time"] <= cutoff), None)
        fresh_cert = next((c["finish"] for c in repairs if c["finish"] <= cutoff and c["proof"]["bound"] > 0), None)
        initial_cert = bool(initial and initial[0]["proof"]["bound"] > 0)
        yield dict(family=family, regime=mode, draw=draw, arm=arm, edit=edit, second=second, clock=clock,
                   initial_offered=bool(initial and initial[0]["source"] != "unidentified"), initial_cert=initial_cert,
                   initial_assignment=initial_cert and initial[0]["assignment"], live_before=ticket_at(tickets, edit - 1) is not None,
                   first_alarm=first_alarm, timely=bool(first_alarm is not None and first_alarm <= edit + EARLY),
                   repair_started=bool(repairs), revalidated=any(c["source"] in ("rebound", "revalidated") for c in ready),
                   rebound=any(c["source"] == "rebound" for c in ready), fresh_cert=fresh_cert,
                   probe_trials=sum(c["probes"] for c in ready), probe_cost=sum(c["probe_cost"] for c in ready),
                   recertified=fresh_cert is not None, clock_live=at_clock is not None, final_live=at_cutoff is not None,
                   second_alarm=repeated and any(second < a["time"] <= second + EARLY for a in alarms), live_fraction=live / RECOVERY,
                   paid_loss=any(p.reward < ledger.floor for p in ledger.paid),
                   clock_return=score("actions" if repeated and clock >= second else base_mode, at_clock),
                   final_return=score("actions" if repeated else base_mode, at_cutoff))


def study(family, shard, output, smoke):
    modes = ("stationary", "actions", "observation_then_actions") if smoke else MODES
    draws = (SMOKE,) if smoke else DRAWS[shard::SHARDS]
    rows = [row for draw, mode in product(draws, modes) for row in compare(family, mode, draw)]
    cells = []
    for mode, arm in product(modes, ARMS):
        group = [r for r in rows if (r["regime"], r["arm"]) == (mode, arm)]
        flags = ("initial_offered", "initial_cert", "initial_assignment", "live_before", "timely", "repair_started", "revalidated",
                 "rebound", "recertified", "clock_live", "final_live", "second_alarm", "paid_loss")
        values = ("probe_trials", "probe_cost", "live_fraction", "clock_return", "final_return")
        cells.append(dict(family=family, regime=mode, arm=arm, draws=len(group),
                          **{field: sum(r[field] for r in group) for field in flags},
                          **{field: mean(r[field] for r in group) for field in values}))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "assignment-repair.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=WORLDS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    study(**vars(parser.parse_args()))

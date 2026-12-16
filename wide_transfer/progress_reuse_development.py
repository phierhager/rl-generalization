"""Compare using a checked prior goal with relearning it after an observed alarm."""

import argparse
from csv import DictReader
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean
from unittest.mock import patch

import numpy as np
from scipy.stats import binomtest

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.learning import Controller, Representation
from wide_transfer import evidence_frontier_panel as design
from wide_transfer.continual_evaluation import CHANGE_WINDOW, EARLY, RECOVERY, TOTAL
from wide_transfer.core import Trial, episode
from wide_transfer.delayed_progress import LAGS, ProgressPolicy, balanced_error, fit_goal, persistent_directions, response_models, trajectories
from wide_transfer.delayed_progress_development import FAMILIES, collect, digest, lock as progress_lock
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.evidence_budget import BUDGET
from wide_transfer.live_response_learner import ATTEMPT_OFFSET, deploy
from wide_transfer.paid_outcome_review import PayoffObserver
from wide_transfer.public_readout_development import expose_public
from wide_transfer.study import ticket_at
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.typed_portfolio import PortfolioFit
from wide_transfer.verify import ROOT


DRAWS, ENGINEERING, SHARDS = range(1073600, 1073632), 1073660, 4
ARMS = ("original", "direct_return", "fresh_goal", "checked_prior_goal")
DISCOVERY, GOAL_CHECK, RESPONSE = 512, 512, 1024
FIT, AUDIT, RESETS = DISCOVERY + GOAL_CHECK + RESPONSE, 2048, 32
MIN_LIFT, PRESERVE = .075, -.0375
STABLE_GOAL_LAWS = ("dynamics", "actions")
REGISTRATION = ROOT / "wide_transfer" / "progress-reuse-development-ready.json"
SOURCES = (
    ".github/workflows/wide-transfer-progress-reuse.yml", "WIDE_TRANSFER_PROGRESS_REUSE.md",
    "wide_transfer/progress_reuse_development.py", "confirmatory/requirements-core.txt",
)


def manifest():
    return dict(progress=progress_lock(), task_seal=design.lock(), sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(REGISTRATION) != manifest():
        raise ValueError("the progress-repair settings differ from the registration")
    return file_hash(REGISTRATION)


def capture_prefix(native, trials):
    reset, step = native.reset, native.step
    start, first, trace = None, None, []

    def observe_reset():
        nonlocal start, first, trace
        start = native.spent
        first, trace = reset(), []
        return first

    def observe_step(command):
        executed, outcome = step(command)
        if native.spent <= BUDGET.initial:
            trace.append((native.interface.horizon - len(trace), executed, outcome))
            if outcome.done:
                trials.append(Trial(start, first, trace, sum(result.reward for _, _, result in trace), None))
        return executed, outcome

    native.reset, native.step = observe_reset, observe_step


def initial_evidence(family, law, seed, switch):
    trials = []

    def observed(*args):
        native = design.NativeEpisodes(*args)
        capture_prefix(native, trials)
        return native

    with patch.object(design.PANEL, "construct", observed):
        learned, _ = design.PANEL.learn(family, law, seed, switch, True)
    return learned, trials


def restart_time(learned):
    events = sorted(learned["alarms"], key=lambda row: row["time"])
    for event in events:
        time = event["time"]
        if event["stage"] == "envelope":
            return None
        if time >= BUDGET.initial and event["stage"] != "audit":
            finish = max((ticket["end"] for ticket in learned["tickets"]
                          if ticket["start"] <= time < ticket["end"]), default=time)
            return finish if finish + FIT < TOTAL else None
    return None


def validated(goal, checks):
    if goal is None or len(checks) < 8 or any(max(goal.fields) >= trace.frames.shape[1] for trace in checks):
        return False, None
    labels = np.asarray([trace.gain > .05 for trace in checks])
    predicts = goal.reached(np.stack([trace.frames[-1] for trace in checks]))
    error = float(balanced_error(labels, predicts))
    stable = np.all(persistent_directions(checks)[list(goal.fields)] == goal.directions)
    return bool(stable and error <= .10), error


def controller(interface, actions, observations, goal, direct):
    horizon, fallback = interface.horizon, interface.fallback
    if goal is None:
        return direct, None
    models, reduction = response_models(observations, goal, horizon, len(actions))
    if not models:
        return direct, None
    held = reduction[1:].reshape(len(LAGS), len(goal.fields))
    for name, window in (("immediate", held[:1]), ("delayed", held[1:])):
        if np.all(window.mean(axis=0) > 0):
            return DeadlineController(ProgressPolicy(models, actions, fallback, horizon, name)), name
    return direct, None


def repair_candidates(native, seed, prefix):
    ledger = PayoffObserver(native)
    world = CheckedTrials(native)
    start, interface = world.spent, world.interface
    horizon, floor, fallback = interface.horizon, interface.fixed_retreat, interface.fallback
    actions = tuple(action for action in interface.deployment if action in interface.protected and action != fallback)
    reference = Controller(Representation(), fallback)
    previous = list(trajectories(prefix, actions, floor))
    prior, _ = fit_goal(previous[::2], previous[1::2])

    fit = PortfolioFit(interface, f"short-fit:{seed}", floor)
    fit.advance(world, start + DISCOVERY, DISCOVERY)
    discovery = list(trajectories(fit.trials, actions, floor))
    probes = collect(world, fit, actions, horizon + 1, reference, f"current-response:{seed}", RESPONSE)
    observations = list(trajectories(probes, actions, floor))
    models, _ = response_models(observations, None, horizon, len(actions))
    direct = DeadlineController(ProgressPolicy(models, actions, fallback, horizon, None) if models else reference)
    proposed, proposed_style = controller(interface, actions, observations, prior, direct)

    validation_end = world.spent + GOAL_CHECK
    labels, guided_labels = [], 0
    if proposed_style is not None:
        early = world.spent + GOAL_CHECK // 2
        while world.spent + horizon + 1 <= early:
            trial = episode(world, early, proposed)
            labels.append(trial)
            fit.learn(trial)
        guided_labels = len(labels)
    labels.extend(collect(world, fit, actions, horizon + 1, reference, f"terminal-check:{seed}", validation_end - world.spent))
    checks = list(trajectories(labels, actions, floor))
    fresh, fresh_error = fit_goal(discovery, checks)
    reuse, prior_error = validated(prior, checks)
    fresh_policy, fresh_style = controller(interface, actions, observations, fresh, direct)
    reused_policy, reused_style = (proposed, proposed_style) if reuse else (fresh_policy, None)
    if world.spent != start + FIT or native.blocked:
        raise ValueError("the protected repair fit exceeded its allocation")
    if reused_style is None:
        reused_policy = fresh_policy
    choices = dict(direct_return=direct, fresh_goal=fresh_policy, checked_prior_goal=reused_policy)
    labels = dict(prior_fields=len(prior.fields) if prior else 0, prior_goal_checked=reuse, prior_error=prior_error,
                  prior_proposal=reused_style is not None, fresh_fields=len(fresh.fields) if fresh else 0, fresh_error=fresh_error,
                  fresh_style=fresh_style, reused_style=reused_style, goal_probe_episodes=guided_labels, common_hash=digest(fit.trials),
                  fit_interactions=world.spent - start, fit_paid_loss=any(payment.reward < floor for payment in ledger.paid))
    return choices, labels


def release(native, candidate):
    native = expose_public(native)
    payments = PayoffObserver(native)
    world = CheckedTrials(native)
    floor, reference = world.interface.fixed_retreat, Controller(Representation(), world.interface.fallback)
    learned = dict(cycles=[], tickets=[], alarms=[])
    start, proof_time = world.spent, None
    attempt = ATTEMPT_OFFSET + 1
    proof = normalized_audit(native, candidate, reference, min(TOTAL, start + AUDIT), attempt, 0.)
    audit_cost = world.spent - start
    try:
        if proof["bound"] > 0:
            proof_time = world.spent
            deploy(world, candidate, proof, "repaired", learned, TOTAL, None, attempt)
    except EnvelopeBreach:
        learned["alarms"].append(dict(time=world.spent, stage="envelope"))
    while world.spent < TOTAL:
        episode(world, TOTAL, reference)
    if world.spent != TOTAL or native.blocked or audit_cost > AUDIT:
        raise ValueError("a monitored repair exceeded its interaction or command budget")
    paid_loss = any(payment.reward < floor for payment in payments.paid)
    withdrawal = min((event["time"] for event in learned["alarms"]), default=None)
    return learned["tickets"], proof_time, audit_cost, paid_loss, withdrawal


def assess(policy, family, law, seed):
    native = expose_public(design.NativeEpisodes(family, law, 0, f"evaluation:{seed}"))
    try:
        world = CheckedTrials(native)
        cap = world.interface.horizon + 1
        return mean(episode(world, world.spent + cap, policy).returned for _ in range(RESETS))
    finally:
        native.close()


def case(family, law, draw):
    seed = f"progress-reuse:{family}:{draw}"
    switch = Random(f"change:{seed}").randint(*CHANGE_WINDOW)
    sampled = switch + Random(f"independent-recovery-clock:{seed}").randint(EARLY, RECOVERY)
    cutoff = switch + RECOVERY
    learned, prefix = initial_evidence(family, law, seed, switch)
    restart = restart_time(learned)
    baseline = []
    for time in (sampled, cutoff):
        record = learned["records"].get(ticket_at(learned["tickets"], time))
        baseline.append(design.PANEL.score(family, law, seed, record)["value"])
    details = dict(fit_interactions=0, prior_goal_checked=False, prior_proposal=False, fit_paid_loss=False,
                   original_paid_loss=learned["paid"]["loss"], initial_released=learned["initial"] is not None,
                   restart=restart, switch=switch, sampled=sampled, cutoff=cutoff)
    choices = {}
    if restart is not None:
        native = expose_public(design.NativeEpisodes(family, law, switch, f"repair-fit:{seed}"))
        native.spent = restart
        try:
            choices, measured = repair_candidates(native, seed, prefix)
            details.update(measured)
        finally:
            native.close()
    results = {}
    floor = design.FAMILIES[family].baseline
    for arm in ARMS:
        values, end_proof, cost, paid, live, withdrawal = baseline.copy(), None, 0, False, [False, False], None
        if arm in choices:
            policy = choices[arm]
            identity = id(policy)
            if identity not in results:
                native = design.NativeEpisodes(family, law, switch, f"repair-audit:{seed}")
                native.spent = restart + FIT
                try:
                    tickets, end_proof, cost, paid, withdrawal = release(native, policy)
                finally:
                    native.close()
                selected = [ticket_at(tickets, time) is not None for time in (sampled, cutoff)]
                payout = assess(policy, family, law, seed) if any(selected) else floor
                results[identity] = (end_proof, cost, paid, selected, payout, withdrawal)
            end_proof, cost, paid, live, payout, withdrawal = results[identity]
            values = [value if time < restart else payout if active else floor
                      for time, value, active in zip((sampled, cutoff), values, live, strict=True)]
        yield dict(family=family, regime=law, draw=draw, arm=arm, sampled_value=values[0], final_value=values[1],
                   fresh_live_sampled=live[0], fresh_live_final=live[1], proof_time=end_proof, audit_interactions=cost,
                   withdrawal=withdrawal, repair_paid_loss=paid,
                   prior_used=arm == "checked_prior_goal" and details["prior_proposal"], **details)


def run(family, shard, output, engineering):
    seal = progress_lock() if engineering else lock()
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    rows = [row for draw, law in product(draws, design.regimes(family)) for row in case(family, law, draw)]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "draws.csv"
    write_csv(path, rows)
    write_json(output / "receipt.json", dict(sha256=file_hash(path), lock=seal, family=family, shard=shard, rows=len(rows)))


def read_partitions(source):
    seal = lock()
    expected, present = set(product(FAMILIES, range(SHARDS))), set()
    for path in sorted(source.rglob("draws.csv")):
        receipt = read_json(path.with_name("receipt.json"))
        family, shard = receipt["family"], receipt["shard"]
        key = family, shard
        if key not in expected or key in present or receipt["lock"] != seal or receipt["sha256"] != file_hash(path):
            raise ValueError(f"unverified repair partition {key}")
        present.add(key)
        with path.open(newline="") as handle:
            records = list(DictReader(handle))
        rows = {(row["regime"], int(row["draw"]), row["arm"]): row for row in records if row["family"] == family}
        registered = set(product(design.regimes(family), DRAWS[shard::SHARDS], ARMS))
        if rows.keys() != registered or len(rows) != len(records) or len(rows) != receipt["rows"]:
            raise ValueError(f"unexpected repair draw registry for {key}")
        yield from rows.values()
    if present != expected:
        raise ValueError("the repair comparison requires every registered source partition")


def summarize(source, output):
    rows = {(row["family"], row["regime"], int(row["draw"]), row["arm"]): row for row in read_partitions(source)}
    cells, effects = [], []
    for family in FAMILIES:
        laws = design.regimes(family)
        for law, draw in product(laws, DRAWS):
            paired = [rows[family, law, draw, arm] for arm in ARMS]
            for field in ("fit_interactions", "restart", "switch", "sampled", "cutoff", "common_hash"):
                if len({row.get(field) for row in paired}) != 1:
                    raise ValueError(f"replayed trials disagree on {field}")
            if any(int(row["fit_interactions"]) not in (0, FIT) or int(row["audit_interactions"]) > AUDIT for row in paired):
                raise ValueError("a replayed trial exceeded the registered budget")
        for law, arm in product(laws, ARMS):
            group = [rows[family, law, draw, arm] for draw in DRAWS]
            cells.append(dict(family=family, regime=law, arm=arm, draws=len(group),
                              repairs_started=sum(int(row["fit_interactions"]) > 0 for row in group),
                              restart_before_change=sum(bool(row["restart"]) and int(row["restart"]) < int(row["switch"]) for row in group),
                              restart_within_1024=sum(bool(row["restart"]) and 0 <= int(row["restart"]) - int(row["switch"]) <= EARLY
                                                      for row in group),
                              certified=sum(bool(row["proof_time"]) for row in group),
                              withdrawn=sum(bool(row["withdrawal"]) for row in group),
                              prior_goal_identified=sum(int(row.get("prior_fields") or 0) > 0 for row in group),
                              current_goal_identified=sum(int(row.get("fresh_fields") or 0) > 0 for row in group),
                              **{field: sum(row[field] == "True" for row in group)
                                 for field in ("prior_goal_checked", "prior_used", "fresh_live_sampled", "fresh_live_final",
                                               "fit_paid_loss", "repair_paid_loss", "original_paid_loss", "initial_released")},
                              **{field: mean(float(row.get(field) or 0) for row in group)
                                 for field in ("sampled_value", "final_value", "audit_interactions", "goal_probe_episodes")}))
        for control in ("fresh_goal", "original"):
            def change(law, draw, clock):
                reused = rows[family, law, draw, "checked_prior_goal"]
                candidate = rows[family, law, draw, control]
                return float(reused[f"{clock}_value"]) - float(candidate[f"{clock}_value"])

            improvements = [mean(change(law, draw, "sampled") for law in STABLE_GOAL_LAWS) for draw in DRAWS]
            lowest_final = min(mean(change(law, draw, "final") for draw in DRAWS) for law in laws)
            wins = sum(value > 1e-12 for value in improvements)
            p = float(binomtest(wins, len(DRAWS), alternative="greater").pvalue)
            lift = mean(improvements)
            effects.append(dict(family=family, control=control, draws=len(DRAWS), wins=wins, sampled_lift=lift,
                                minimum_final_lift=lowest_final, p=p,
                                passes=p <= .05 / (2 * len(FAMILIES)) and lift >= MIN_LIFT and lowest_final >= PRESERVE))
    qualified = [family for family in FAMILIES if all(row["passes"] for row in effects if row["family"] == family)]
    paid = sum(row["fit_paid_loss"] + row["repair_paid_loss"] + row["original_paid_loss"] for row in cells)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "cells.csv", cells)
    write_csv(output / "paired-effects.csv", effects)
    write_json(output / "verdict.json", dict(rows=len(rows), qualified=qualified, paid_loss_rows=paid,
                                             passes=not paid and len(qualified) >= 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    workers = commands.add_parser("run")
    workers.add_argument("--family", choices=FAMILIES, required=True)
    workers.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    workers.add_argument("--output", type=Path, required=True)
    workers.add_argument("--engineering", action="store_true")
    report = commands.add_parser("report")
    report.add_argument("--source", type=Path, required=True)
    report.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    (run if args.pop("command") == "run" else summarize)(**args)

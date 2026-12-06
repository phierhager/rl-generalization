"""Detect in-class action-response drift and check a remapped policy on fresh episodes."""

import argparse
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from online_study.learning import Controller, Representation
from wide_transfer.core import episode
from wide_transfer.directional_monitor_development import SequentialRanks
from wide_transfer.envelope_audit_development import normalized_audit
from wide_transfer.repeated_action_panel import RepeatedActionEpisodes
from wide_transfer.spatial_fit import observed_goals
from wide_transfer.spatial_repair_development import probe as contextual_probes
from wide_transfer.spatial_search import view
from wide_transfer.stochastic_composition_development import policy, probe
from wide_transfer.stochastic_effects import ResponseSet, checked_responses, lower_event


DRAWS = range(899000, 899016)
REGIMES = ("stationary_noise", "actions_with_noise", "permutation_with_noise")
CALIBRATION = 32


class ChangedSemantics(RepeatedActionEpisodes):
    def __init__(self, mode, switch, source):
        super().__init__("cube", "dynamics", 0, source)
        self.edit = switch if mode != "stationary_noise" else float("inf")
        commands = {tuple(command): index for index, command in enumerate(self.task.commands)}
        if mode == "permutation_with_noise":
            self.remapping = {index: (index + 5) % len(commands) for index in commands.values()}
        else:
            self.remapping = {index: commands[(*command[:-1], (1, 0, 2)[command[-1]])]
                              for command, index in commands.items()}

    def step(self, action):
        intervention = self.remapping.get(action, action) if self.spent >= self.edit else action
        executed, result = super().step(intervention)
        return (action if executed == intervention else executed), result


def sample(world, controller):
    return episode(world, world.spent + world.interface.horizon + 1, controller)


def observations(trial, models):
    previous, errors = trial.observation, []
    for _, action, result in trial.trace:
        before, after = view(previous), view(result.observation)
        previous = result.observation
        if action in models and before is not None and after is not None:
            expected, valid = models[action].predict(before.ravel())
            errors.append(not valid or not np.array_equal(expected, after.ravel()))
    return 1 - trial.returned, mean(errors) if errors else 0.0


def first_alarms(world, controller, models, reference, seed, switch):
    indices = ("return", "responses", "either", "guard")
    detectors = [SequentialRanks(f"watch:{seed}:{index}", values)
                 for index, values in enumerate(zip(*reference, strict=True))]
    times = dict.fromkeys(indices)
    later, solution_lengths = [], []
    while world.spent + world.interface.horizon + 1 <= switch + 1536:
        trial = sample(world, controller)
        if trial.start >= switch:
            later.append(trial.returned)
            if trial.returned > world.interface.fixed_retreat:
                solution_lengths.append(len(trial.trace))
        scores = [detector.observe(value) for detector, value in zip(detectors, observations(trial, models), strict=True)]
        events = (scores[0] >= 20, scores[1] >= 20, max(scores) >= 40, trial.alarm is not None)
        for key, event in zip(indices, events, strict=True):
            if event and times[key] is None:
                times[key] = world.spent
    return times, mean(later) if later else world.interface.fixed_retreat, mean(solution_lengths) if solution_lengths else None


def rekey(models, rows, actions):
    findings = {}
    alternates = {action: response.nominal for action, response in models.items()}
    tail = .05 / (2 * len(actions) * len(alternates))
    for command in actions:
        counts = []
        for part in rows:
            votes = Counter()
            for before, after in part[command]:
                for effect, operator in alternates.items():
                    state, valid = operator.predict(before)
                    votes[effect] += valid and np.array_equal(state, after)
            counts.append(votes.most_common(2))
        sizes = [len(part[command]) for part in rows]
        if min(sizes) < 3 or any(not fold or fold[0][1] < .60 * n or len(fold) > 1 and fold[0][1] == fold[1][1]
                                for fold, n in zip(counts, sizes, strict=True)):
            continue
        chosen = counts[0][0][0]
        if chosen != counts[1][0][0]:
            continue
        lower = min(lower_event(fold[0][1], n, tail) for fold, n in zip(counts, sizes, strict=True))
        findings[command] = ResponseSet(alternates[chosen], tuple(effect for name, effect in alternates.items() if name != chosen),
                                        lower, 0.0)
    return findings


def repaired(seed, mode, switch, floor, shape, goals, models, alarm):
    if alarm is None or alarm <= switch:
        return False, 0, 0, floor
    replay = ChangedSemantics(mode, switch, f"release:{seed}")
    try:
        previous = policy(replay, "response_set", models, shape, goals)
        while replay.spent < alarm:
            sample(replay, previous)
        if replay.spent != alarm:
            raise ValueError("the matched repair replay disagreed at its issuance time")
        end = alarm + 2048
        fresh = contextual_probes(replay, 16, end - 512, f"rekey:{seed}")
        actions = tuple(action for action in replay.interface.protected if action != replay.interface.fallback)
        matches = rekey(models, fresh, actions)
        if not matches:
            return False, 0, replay.spent - alarm, replay.interface.fixed_retreat
        reference = Controller(Representation(), replay.interface.fallback)
        proof = normalized_audit(replay, policy(replay, "response_set", matches, shape, goals), reference, end, 2, 0.0)
        cost = replay.spent - alarm
    finally:
        replay.close()
    approved = proof["bound"] > 0
    evaluation = ChangedSemantics(mode, 0, f"checking-repair:{seed}")
    try:
        candidate = policy(evaluation, "response_set", matches, shape, goals)
        value = mean(sample(evaluation, candidate).returned for _ in range(32)) if approved else evaluation.interface.fixed_retreat
    finally:
        evaluation.close()
    return approved, len(matches), cost, value


def case(draw):
    seed = f"stochastic-repair:{draw}"
    baseline = ChangedSemantics("stationary_noise", 0, f"training:{seed}")
    try:
        (first, second, check), trials, shape, actions = probe(baseline, seed)
        goals = observed_goals(trials, shape, baseline.interface.fixed_retreat)
        models = checked_responses(first, second, check, actions)
    finally:
        baseline.close()
    audit = ChangedSemantics("stationary_noise", 0, f"first-audit:{seed}")
    try:
        guard = policy(audit, "response_set", models, shape, goals)
        reference = Controller(Representation(), audit.interface.fallback)
        admitted = bool(models) and normalized_audit(audit, guard, reference, 4096, 1, 0.0)["bound"] > 0
    finally:
        audit.close()
    calibration = ChangedSemantics("stationary_noise", 0, f"calibration:{seed}")
    try:
        incumbent = policy(calibration, "response_set", models, shape, goals)
        examples = [observations(sample(calibration, incumbent), models) for _ in range(CALIBRATION)] if admitted else []
    finally:
        calibration.close()
    switch = Random(seed).randint(384, 767)
    for mode in REGIMES:
        release = ChangedSemantics(mode, switch, f"release:{seed}")
        try:
            incumbent = policy(release, "response_set", models, shape, goals)
            times, stale, length = (first_alarms(release, incumbent, models, examples, seed, switch) if admitted
                                    else ({}, release.interface.fixed_retreat, None))
            approval, count, cost, value = repaired(seed, mode, switch, release.interface.fixed_retreat,
                                                    shape, goals, models, times.get("either"))
        finally:
            release.close()
        early = {f"{name}_early": name in times and times[name] is not None and switch < times[name] <= switch + 1024
                 for name in ("return", "responses", "either", "guard")}
        yield dict(draw=draw, regime=mode, admitted=admitted, stale=stale, stale_solution_length=length,
                   repaired=approval, models=count, cost=cost, value=value,
                   prior_alarm=any(time is not None and time <= switch for time in times.values()), **early)


def develop(shard, output):
    rows = [row for draw in DRAWS[shard::4] for row in case(draw)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    summary = []
    for mode in REGIMES:
        group = [row for row in rows if row["regime"] == mode]
        lengths = [row["stale_solution_length"] for row in group if row["stale_solution_length"] is not None]
        summary.append(dict(regime=mode, draws=len(group), **{field: sum(row[field] for row in group) for field in
                            ("admitted", "return_early", "responses_early", "either_early", "guard_early", "prior_alarm", "repaired")},
                            stale_solution_length=mean(lengths) if lengths else None,
                            **{field: mean(row[field] for row in group) for field in ("models", "cost", "stale", "value")}))
    write_csv(output / "stochastic-repair.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(4), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    develop(args.shard, args.output)

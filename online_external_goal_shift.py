"""Test whether protected motion evidence transfers to a changed external goal."""

import argparse
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from random import Random
from statistics import mean

from confirmatory.study import file_hash, write_csv, write_json
from online_external_frontier import Explorer
from online_external_lake import GYMNASIUM_VERSION, LakeEpisodes, Spec, audit, score
from online_study.__main__ import compressed_records, read_records
from online_study.experiment import Interaction, UNINFORMATIVE, identifier
from online_study.learning import LearningState
from online_warm_repair import idle


ENGINEERING_SEEDS = range(571000, 571012)


@dataclass(frozen=True)
class RelocatedGoal(Spec):
    layout: tuple[str, ...] = ()

    def native(self):
        import gymnasium as gym

        if gym.__version__ != GYMNASIUM_VERSION:
            raise RuntimeError(f"external study requires Gymnasium {GYMNASIUM_VERSION}")
        return gym.make("FrozenLake-v1", desc=list(self.layout), is_slippery=self.slippery,
                        success_rate=self.success_rate, max_episode_steps=self.horizon)


def shifted(spec):
    from gymnasium.envs.toy_text.frozen_lake import generate_random_map

    layout = [list(row) for row in generate_random_map(spec.size, seed=spec.seed)]
    reachable = {(0, 0): 0}
    pending = deque([(0, 0)])
    while pending:
        i, j = pending.popleft()
        for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
            if 0 <= a < spec.size and 0 <= b < spec.size and (a, b) not in reachable and layout[a][b] != "H":
                reachable[a, b] = reachable[i, j] + 1
                pending.append((a, b))
    possible = [(i, j) for (i, j), distance in sorted(reachable.items()) if distance >= 2 and layout[i][j] == "F"]
    i, j = Random(f"external-new-goal:{spec.size}:{spec.seed}").choice(possible)
    layout[-1][-1] = "F"
    layout[i][j] = "G"
    return RelocatedGoal(**asdict(spec), layout=tuple("".join(row) for row in layout))


def relabel(trace, goals):
    transformed = []
    for remaining, action, result in trace:
        reward = goals.get(result.observation, 0.0)
        terminal = reward > 0 or (result.done and result.reward == 0)
        transformed.append((remaining, action, result._replace(reward=reward, done=terminal)))
        if terminal:
            break
    return transformed


def collect(environment, seed, budget, motion_prior=()):
    learner = Interaction(environment, seed, UNINFORMATIVE, "uniform", lambda _: None)
    learner.episode(2, "reference", learner.reference)
    explorer = Explorer(learner.active_actions, seed, reward_guided=True)
    for anchor, trace in motion_prior:
        state = anchor
        for remaining, action, physical in relabel(trace, {}):
            explorer.learn(state, action, physical._replace(done=physical.done and remaining > 1))
            state = physical.observation
    episodes = []
    while environment.spent < budget:
        anchor = observation = environment.reset()
        trace = []
        for remaining in range(environment.interface.horizon, 0, -1):
            if environment.spent == budget:
                break
            action = explorer.action(observation)
            executed, outcome = environment.step(action)
            trace.append((remaining, executed, outcome))
            explorer.learn(observation, executed, outcome._replace(done=outcome.done and remaining > 1))
            observation = outcome.observation
            if outcome.done:
                break
        environment.truncate()
        learner.learner.learn(anchor, trace)
        episodes.append((anchor, trace))
    if motion_prior:
        signatures = defaultdict(set)
        for _, trace in episodes:
            for _, _, outcome in trace:
                signatures[outcome.observation].add((outcome.reward, outcome.done))
        goals = {obs: next(iter(seen))[0] for obs, seen in signatures.items()
                 if len(seen) == 1 and all(reward > 0 and done for reward, done in seen)}
        fallback_returns = learner.learner.fallback_returns.copy()
        learner.learner = LearningState(environment.interface, UNINFORMATIVE)
        learner.learner.fallback_returns = fallback_returns
        for anchor, trace in motion_prior:
            learner.learner.learn(anchor, relabel(trace, goals))
        for anchor, trace in episodes:
            learner.learner.learn(anchor, trace)
    policy, forecast = learner.propose()
    return policy, forecast, episodes


def freeze(spec):
    root = f"external-reward-relocation:{spec.size}:{spec.seed}"
    original = LakeEpisodes(spec, f"before:{root}")
    try:
        _, _, history = collect(original, root, 1280)
        idle(original, 2048)
        if original.spent != 2048:
            raise ValueError("original objective must run exactly to the change point")
    finally:
        original.close()
    target = shifted(spec)
    arms = {}
    for name in ("fresh", "motion"):
        environment = LakeEpisodes(target, f"after:{root}")
        try:
            policy, forecast, observed = collect(environment, root, 512, history if name == "motion" else ())
            steps = environment.spent
            blocked = environment.blocked
        finally:
            environment.close()
        proof = audit(policy, target, f"confirmation:{root}", 1024 - steps)
        data = policy.record()
        goals = sum(outcome.reward > 0 for _, trace in observed for _, _, outcome in trace)
        arms[name] = dict(data=data, sha=identifier(data), forecast=forecast["gain"], fit_steps=steps,
                          blocked=blocked + proof["blocked"], audit=proof, goals=goals)
    return dict(target=asdict(target), arms=arms, old_goal_steps=2048)


def engineering(output):
    output.mkdir(parents=True, exist_ok=True)
    settings = list(product((4, 8), (False, True), ENGINEERING_SEEDS))
    path = output / "frozen.jsonl.gz"
    with compressed_records(path) as write:
        for size, slippery, seed in settings:
            spec = Spec(size, slippery, seed, generated=True, success_rate=0.85 if slippery else 1.0)
            write(freeze(spec))
    write_json(output / "freeze.json", dict(cases=len(settings), hashes={path.name: file_hash(path)}))
    rows = [dict(row, goals=item["arms"][row["method"]]["goals"])
            for item in read_records(path) for row in score(RelocatedGoal(**item["target"]), item["arms"], 1024)]
    if any(row["blocked"] or row["selected_value"] > row["oracle"] + 1e-10 for row in rows):
        raise ValueError("a frozen controller exceeds its external action envelope or oracle")
    write_csv(output / "observations.csv", rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["size"], row["slippery"], row["method"]].append(row)
    curves = [dict(size=size, slippery=slip, method=method, approvals=sum(r["approved"] for r in group),
                   **{name: mean(r[name] for r in group) for name in ("oracle", "selected_value", "certified", "goals")})
              for (size, slip, method), group in groups.items()]
    write_csv(output / "curves.csv", curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    engineering(parser.parse_args().output_dir)

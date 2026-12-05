"""Offline logs and evaluation dynamics for the three study families."""

import hashlib
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np


FAMILIES = ("branching", "continuous", "pendulum")
DATASET = "mujoco/invertedpendulum/medium-v0"
LOG_STEPS = 4096
BRANCH_GRID = np.array([0.78, 0.82, 0.86, 0.90, 0.94, 0.98])
BRANCH_ALLOWANCE = 0.04
PUBLIC_COHORTS = 20
PUBLIC_DEVELOPMENT = 4
PUBLIC_RESETS = 128
BRANCH_TERMINAL = np.array([0.4] * 7 + [1.0, 0.0])


def random_stream(*parts):
    seed = hashlib.sha256(repr(parts).encode()).digest()[:8]
    return np.random.default_rng(int.from_bytes(seed, "little"))


@dataclass(frozen=True)
class Log:
    states: np.ndarray
    actions: np.ndarray
    successors: np.ndarray
    rewards: np.ndarray
    terminated: np.ndarray
    episodes: np.ndarray
    source: np.ndarray

    def select(self, mask):
        return Log(*(field[mask] for field in vars(self).values()))


@dataclass(frozen=True)
class Dataset:
    log: Log
    actions: np.ndarray
    initial: np.ndarray
    identity: str


def branch_parameters(seed, world):
    # Draw the stronger primitive independently for each offline dataset.
    source = random_stream("branching", seed, "parameters").permutation([0.94, 0.98])
    if world == "outside":
        return np.maximum(0.0, source - 0.44)
    if world == "source" or world == "invariant":
        return source
    return source - BRANCH_ALLOWANCE


def branch_destination(state, action):
    lane, key = state % 4, state >= 4
    lane = (lane + (-1 if action == 1 else 1)) % 4
    return lane + 4 * (key or lane == 1)


def branch_transition(parameters):
    probabilities = np.zeros((9, 3, 9))
    for state in range(8):
        probabilities[state, 0, state] = 1.0
        for action, probability in enumerate(parameters, 1):
            probabilities[state, action, branch_destination(state, action)] = probability
            probabilities[state, action, 8] = 1.0 - probability
    probabilities[8, :, 8] = 1.0
    return probabilities


def reset_grid(shifted=False):
    positions = np.linspace(-1.0, 1.0, 9)
    if shifted:
        positions *= 1.35
    return np.array([(position, velocity) for position in positions for velocity in (-0.25, 0.0, 0.25)])


def continuous_step(states, actions, damping, gain):
    velocities = np.clip(damping * states[..., 1] + gain * actions, -2.0, 2.0)
    positions = states[..., 0] + 0.2 * velocities
    rewards = np.clip(1.0 - 0.5 * positions ** 2 - 0.05 * actions ** 2, 0.0, 1.0)
    failure = np.abs(positions) > 1.75
    rewards = np.where(failure, 0.0, rewards)
    return np.stack((positions, velocities), axis=-1), rewards, failure


def continuous_parameters(seed, world):
    damping = float(random_stream("continuous", seed, "parameters").choice((0.5, 0.9)))
    gains = {"source": 0.20, "invariant": 0.20, "within": 0.24, "shifted_start": 0.24,
             "outside": -0.20}
    return damping, gains[world]


def controlled(family, seed, coverage, source_evidence, steps=LOG_STEPS):
    """Produce fixed-size logs. Source streams stay fixed across target coverage arms."""
    records = []
    starts = np.array([[0.0], [1.0], [2.0]]) if family == "branching" else reset_grid()
    for source in (False, True):
        rng = random_stream(family, seed, source)
        explore = source_evidence if source else coverage
        world = "source" if source else "within"
        branch_p = branch_parameters(seed, world)
        damping, gain = continuous_parameters(seed, world)
        state = None
        episode = int(source) * steps
        length = 0
        for _ in range(steps // 2):
            if state is None:
                state = starts[rng.integers(len(starts))].copy()
                episode += 1
                length = 0
            if family == "branching":
                action = int(rng.integers(1, 3)) if rng.random() < explore else 0
                next_state = int(state[0])
                if action:
                    next_state = branch_destination(next_state, action) if rng.random() < branch_p[action - 1] else 8
                successor = np.array([float(next_state)])
                reward, done = 0.0, next_state == 8
            else:
                nominal = np.round(np.clip(-0.4 * state[0] - 0.2 * state[1], -0.5, 0.5) * 4) / 4
                if rng.random() < explore:
                    action = float(rng.choice((-1.0, -0.75, 0.75, 1.0)))
                else:
                    action = float(nominal)
                successor, reward, done = continuous_step(state, action, damping, gain)
            records.append((state, action, successor, reward, done, episode, source))
            length += 1
            state = None if done or length == 64 else successor
    columns = (np.asarray(column) for column in zip(*records, strict=True))
    actions = np.arange(3.0) if family == "branching" else np.linspace(-1.0, 1.0, 9)
    initial = np.array([[0.0]]) if family == "branching" else reset_grid()
    return Dataset(Log(*columns), actions, initial, f"{family}:{seed}:{coverage}:{source_evidence}:{steps}")


def public_path():
    root = Path(os.environ.get("MINARI_DATASETS_PATH", Path.home() / ".minari" / "datasets"))
    return root / DATASET / "data"


def public_cohorts(ids):
    return np.array_split(random_stream(DATASET, "cohorts").permutation(sorted(ids)), PUBLIC_COHORTS)


@lru_cache(maxsize=1)
def public_corpus():
    import minari
    from .dataset_pin import PUBLIC_FILES, fetch_public_files

    path = public_path()
    fetch_public_files(path)
    for name, digest in PUBLIC_FILES.items():
        with (path / name).open("rb") as handle:
            calculated = hashlib.file_digest(handle, "sha256").hexdigest()
        if calculated != digest:
            raise ValueError(f"Minari dataset checksum mismatch for {name}")
    dataset = minari.load_dataset(DATASET, download=False)
    if dataset.total_episodes != 1040 or dataset.total_steps != 99075:
        raise ValueError("Minari dataset does not match the preregistered revision")
    episodes = {episode.id: episode for episode in dataset.iterate_episodes()}
    return dataset, episodes, public_cohorts(episodes)


def public_dataset(cohort, experiment="confirmatory"):
    _, episodes, cohorts = public_corpus()
    if experiment in {"audit-center", "native-center"} and cohort >= PUBLIC_DEVELOPMENT:
        test = np.concatenate(cohorts[PUBLIC_DEVELOPMENT:])
        ids = random_stream(DATASET, f"{experiment}-cohorts").permutation(test)
        cohorts = cohorts[:PUBLIC_DEVELOPMENT] + np.array_split(ids, PUBLIC_COHORTS - PUBLIC_DEVELOPMENT)
    records = []
    for episode_id in cohorts[cohort]:
        episode = episodes[episode_id]
        count = len(episode.actions)
        records.append((episode.observations[:-1], episode.actions.reshape(-1), episode.observations[1:],
                        episode.rewards, episode.terminations, np.full(count, episode_id),
                        np.zeros(count, dtype=bool)))
    columns = [np.concatenate(column) for column in zip(*records, strict=True)]
    initial = np.array([episodes[episode_id].observations[0] for episode_id in cohorts[cohort]])
    identity = f"{DATASET}:{cohort}:" + ",".join(str(episode_id) for episode_id in sorted(cohorts[cohort]))
    return Dataset(Log(*columns), np.linspace(-3.0, 3.0, 9), initial, identity)


def reset_seeds(split, experiment="confirmatory"):
    start = 62000 if split == "development" else 72000
    if experiment == "certificate":
        start += 60000
    elif experiment == "audit-center":
        start += 120000
    elif experiment == "native-center":
        start += 180000
    return range(start, start + PUBLIC_RESETS)

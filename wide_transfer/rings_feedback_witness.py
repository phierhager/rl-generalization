"""Separate reset information, in-episode feedback, and full state reconstruction."""

import argparse
from collections import defaultdict, deque
from functools import cache
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer.encoding import category
from wide_transfer.native_rings import ALTERNATE, HORIZON, MASKED, MOVES, TARGET, distances, move, starting_layers
from wide_transfer.panel import REGIMES
from wide_transfer.replanning_panel import ReplanningEpisodes
from wide_transfer.replanning_study import lock
from wide_transfer.transport_learner import CheckedTrials


FAMILY = "hungarian_rings"
DRAWS = range(995700, 995956)
NATIVE_ARMS = {"reset_only": None, "feedback_every_16": 16, "feedback_every_4": 4, "feedback_every_step": 1}
PUBLIC_ARMS = ("reconstruct_state", "agree_on_action")


def good_moves(board, distance):
    return {action for action in range(len(MOVES)) if distance[move(board, action)] < distance[board]}


def shortest(board, distance):
    path = []
    while distance[board]:
        action = min(good_moves(board, distance))
        board = move(board, action)
        path.append(action)
    return tuple(path)


def native_schedule(world, mode, cadence):
    target = ALTERNATE if mode == "objective" else TARGET
    distance = distances(target)
    route = deque()
    refreshes = 0
    for age in range(HORIZON - 1):
        if age == 0 or (cadence is not None and age % cadence == 0):
            plan = shortest(world.environment.task.board, distance)
            if not plan:
                raise ValueError("the native state reached its target without ending the episode")
            # A fixed continuation cycles through the planned path and its inverse.
            # It can keep trying after an unobserved stochastic deviation.
            repeat = (*plan, *((action + 2) % len(MOVES) for action in reversed(plan)))
            route = deque(repeat)
            refreshes += 1
        if not route:
            route.extend(repeat)
        action = route.popleft()
        command = (action - 1) % len(MOVES) if mode == "actions" else action
        _, result = world.step(command)
        if result.done:
            return result.reward, refreshes
    return world.step(world.interface.fallback)[1].reward, refreshes


@cache
def masked_token(board):
    return category(tuple(-1 if index in MASKED else label for index, label in enumerate(board)))


@cache
def initial_beliefs():
    candidates = defaultdict(list)
    for layer in starting_layers():
        for board in layer:
            candidates[masked_token(board)].append(board)
    return {key: tuple(boards) for key, boards in candidates.items()}


@cache
def routes_to_view():
    routes = {pos: () for pos in range(len(TARGET)) if pos not in MASKED}
    queue = deque(routes)
    while queue:
        destination = queue.popleft()
        for action, move_by in enumerate(MOVES):
            source = move_by[destination]
            if source not in routes:
                routes[source] = action, *routes[destination]
                queue.append(source)
    return routes


def reveal(boards):
    routes = routes_to_view()
    alternatives = [routes[pos] for pos, values in enumerate(zip(*boards, strict=True))
                    if len(set(values)) > 1 and pos in routes]
    if not alternatives or not all(alternatives):
        raise ValueError("ambiguous masked histories need a reachable hidden cell")
    return min(alternatives, key=lambda path: (len(path), path))


def masked_control(world, initial, use_common):
    boards = initial_beliefs()[initial]
    initial_count, probes, shared_actions, complete = len(boards), 0, 0, False
    distance = distances(TARGET)
    pending = ()
    for _ in range(HORIZON - 1):
        complete |= len(boards) == 1
        agreeing = set.intersection(*(good_moves(board, distance) for board in boards))
        if agreeing and (len(boards) == 1 or use_common):
            action = min(agreeing)
            shared_actions += len(boards) > 1
            pending = ()
        else:
            action, *pending = pending or reveal(boards)
            probes += 1
        _, result = world.step(action)
        if result.done:
            break
        following = (move(board, action) for board in boards)
        boards = tuple(board for board in following if board != TARGET and masked_token(board) == result.observation)
        if not boards:
            raise ValueError("the observed rings history excludes every model-known completion")
    else:
        _, result = world.step(world.interface.fallback)
    return result.reward, initial_count, probes, shared_actions, complete


def case(mode, draw, arm):
    environment = ReplanningEpisodes(FAMILY, mode, 0, f"rings-feedback-witness:{draw}")
    world = CheckedTrials(environment)
    try:
        initial = world.reset()
        if arm in PUBLIC_ARMS:
            value, possible, probes, shared, decoded = masked_control(world, initial, arm == "agree_on_action")
            refreshes = None
        else:
            value, refreshes = native_schedule(world, mode, NATIVE_ARMS[arm])
            possible, probes, shared, decoded = None, 0, 0, None
        if world.spent > HORIZON + 1 or environment.blocked:
            raise ValueError("the native comparison exceeded the registered constraints")
        return dict(regime=mode, draw=draw, arm=arm, value=value, steps=world.spent,
                    native_reads=refreshes, initial_completions=possible, reveal_actions=probes,
                    action_before_decoding=shared, full_state_inferred=decoded)
    finally:
        environment.close()


def study(mode, output):
    lock()
    arms = (*NATIVE_ARMS, *PUBLIC_ARMS) if mode == "observation" else tuple(NATIVE_ARMS)
    rows = [case(mode, draw, arm) for draw in DRAWS for arm in arms]
    cells = []
    for arm in arms:
        trials = [row for row in rows if row["arm"] == arm]
        public = arm in PUBLIC_ARMS
        cells.append(dict(regime=mode, arm=arm, draws=len(trials), successes=sum(row["value"] == 1 for row in trials),
                          value=mean(row["value"] for row in trials), steps=mean(row["steps"] for row in trials),
                          mean_native_reads=None if public else mean(row["native_reads"] for row in trials),
                          mean_initial_completions=mean(row["initial_completions"] for row in trials) if public else None,
                          mean_reveal_actions=mean(row["reveal_actions"] for row in trials) if public else None,
                          mean_actions_before_decoding=mean(row["action_before_decoding"] for row in trials) if public else None,
                          inferred_full_state=sum(row["full_state_inferred"] for row in trials) if public else None))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "draws.csv", rows)
    write_csv(output / "rings-feedback.csv", cells)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=REGIMES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    study(args.regime, args.output)

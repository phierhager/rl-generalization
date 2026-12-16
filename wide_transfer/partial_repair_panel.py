"""Native graph constraints, capacitated service routes, and continuous hopping."""

from functools import cache
from random import Random

import numpy as np

from wide_transfer.certified_feedback_panel import axis_commands
from wide_transfer.envelope_learner import EnvelopeInterface
from wide_transfer.envelope_panel import OUTSIDE, EnvelopeEpisodes, Family
from wide_transfer.panel import FALLBACK, REGIMES
from wide_transfer.typed_portfolio import NumericalTokens


NODES, CONNECTIVITY, COLOR_SLIP = 8, .5, .12
CUSTOMERS, CAPACITY, DEMAND_LIMIT, DEPOT_COST = 6, 5, 4, 2.0
HOPPER_GAIN, HOP_REWARD, HOP_HOLD, HOP_ALT_REWARD, HOP_ALT_HOLD = .75, .75, 8, .90, 12
FAMILIES = {"graph_coloring": Family(NODES + 1), "capacitated_routing": Family(2 * CUSTOMERS + 2),
            "hopper": Family(140), "coloring_unprotected": Family(NODES + 1, qualified=False)}


def regimes(family):
    return REGIMES if FAMILIES[family].qualified else OUTSIDE


def oracle_upper(_family, _regime, _draw):
    return 1.0


def minimum_coloring(adjacency, assigned=None):
    size = len(adjacency)
    base = [-1] * size if assigned is None else list(map(int, assigned))
    order = sorted((node for node in range(size) if base[node] < 0),
                   key=lambda node: (-int(adjacency[node].sum()), node))
    neighbours = [np.flatnonzero(row) for row in adjacency]
    fixed = {color for color in base if color >= 0}
    unused = [color for color in range(size) if color not in fixed]

    def color_next(index, used, remaining):
        if index == len(order):
            return True
        node = order[index]
        blocked = {base[adjacent] for adjacent in neighbours[node]}
        allowed = [color for color in used if color not in blocked]
        if remaining:
            allowed.append(remaining[0])
        for color in allowed:
            base[node] = color
            reused = color in used
            next_used = used if reused else (*used, color)
            next_remaining = remaining if reused else remaining[1:]
            if color_next(index + 1, next_used, next_remaining):
                return True
        base[node] = -1
        return False

    for count in range(max(1, len(fixed)), size + 1):
        if color_next(0, tuple(sorted(fixed)), tuple(unused[:count - len(fixed)])):
            return np.asarray(base, dtype=int)
    raise ValueError("a graph could not be colored even with one color per vertex")


def optimal_visits(coordinates, demands, depot_cost):
    distances = np.linalg.norm(coordinates[:, None] - coordinates[None], axis=2)
    all_customers = (1 << (len(demands) - 1)) - 1

    @cache
    def solve(visited, position, remaining):
        if visited == all_customers:
            return (0.0, ()) if position == 0 else (distances[position, 0] + depot_cost, (0,))
        options = []
        if position != 0:
            cost, tail = solve(visited, 0, CAPACITY)
            options.append((distances[position, 0] + depot_cost + cost, (0, *tail)))
        for node in range(1, len(demands)):
            mark = 1 << (node - 1)
            if visited & mark or demands[node] > remaining:
                continue
            cost, tail = solve(visited | mark, node, remaining - int(demands[node]))
            options.append((distances[position, node] + cost, (node, *tail)))
        return min(options)

    return solve(0, 0, CAPACITY)


@cache
def coloring_kernels():
    import jax
    from jumanji.environments.logic.graph_coloring.env import GraphColoring
    from jumanji.environments.logic.graph_coloring.generator import RandomGenerator

    native = GraphColoring(RandomGenerator(NODES, CONNECTIVITY))
    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey


@cache
def routing_kernels():
    import jax
    from jumanji.environments.routing.cvrp.env import CVRP
    from jumanji.environments.routing.cvrp.generator import UniformGenerator

    native = CVRP(UniformGenerator(CUSTOMERS, CAPACITY, DEMAND_LIMIT))

    @jax.jit
    def increase_demand(state):
        pending = (~state.visited_mask[1:]).astype(state.demands.dtype)
        demands = state.demands.at[1:].add(pending)
        updated = state.replace(demands=demands)
        return updated, native._state_to_observation(updated)

    return jax.jit(native.reset), jax.jit(native.step), jax.random.PRNGKey, increase_demand


class ColoringTask:
    actions = tuple(range(NODES))

    def __init__(self, rng, spec):
        self.rng, self.floor, self.protected = rng, spec.baseline, spec.qualified
        self.slips = Random(rng.getrandbits(64))
        self.start, self.advance, self.make_key = coloring_kernels()
        width = NODES ** 2 + 2 * NODES + 1
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def read(self, masked):
        graph = np.asarray(self.state.adj_matrix, dtype=int)
        if masked:
            graph = graph.copy()
            graph[:, ::2] = -1
        return self.encoder.read(np.r_[graph.ravel(), self.state.colors, self.state.action_mask,
                                       self.state.current_node_index], revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.state, _ = self.start(self.make_key(np.uint32(self.rng.getrandbits(32))))
        return self.read(regime == "observation" and active)

    def step(self, command, regime, active):
        if regime == "actions" and active:
            command = NODES - command - 1
        if regime == "dynamics" and active and self.slips.random() < COLOR_SLIP:
            command = (command + self.slips.randrange(1, NODES)) % NODES
        valid = bool(self.state.action_mask[command])
        self.state, timestep = self.advance(self.state, np.int32(command))
        done = bool(timestep.last())
        payout = 0.0
        if done and not valid:
            payout = self.floor if self.protected else 0.0
        elif done:
            _, counts = np.unique(np.asarray(self.state.colors), return_counts=True)
            if regime == "objective" and active:
                gain = (NODES ** 2 + 1 - int(counts @ counts)) / (NODES ** 2 + 1 - NODES)
            else:
                optimum = len(np.unique(minimum_coloring(np.asarray(self.state.adj_matrix))))
                gain = (NODES + 1 - len(counts)) / (NODES + 1 - optimum)
            payout = self.floor + (1 - self.floor) * gain
        return self.read(regime == "observation" and active), float(payout), done

    def close(self):
        pass


class RoutingTask:
    actions = tuple(range(CUSTOMERS + 1))

    def __init__(self, rng, spec):
        self.rng, self.floor, self.horizon = rng, spec.baseline, spec.horizon
        self.start, self.advance, self.make_key, self.increase_demand = routing_kernels()
        width = 5 * (CUSTOMERS + 1) + 2 * CUSTOMERS + 2
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def changed(self, regime, active):
        if regime == "dynamics" and active and not self.surcharge:
            self.state, self.observation = self.increase_demand(self.state)
            self.surcharge = True

    def read(self, masked):
        fields = self.observation
        coordinates = np.asarray(fields.coordinates)
        if masked:
            coordinates = coordinates.copy()
            coordinates[1::2] = -1
        return self.encoder.read(np.r_[coordinates.ravel(), fields.demands, fields.unvisited_nodes, fields.position,
                                       fields.trajectory, fields.capacity, fields.action_mask], revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.surcharge, self.returned, self.steps, self.distance = False, 0, 0, 0.0
        self.state, timestep = self.start(self.make_key(np.uint32(self.rng.getrandbits(32))))
        self.observation = timestep.observation
        self.locations = np.asarray(self.state.coordinates, dtype=float)
        self.changed(regime, active)
        return self.read(regime == "observation" and active)

    def step(self, command, regime, active):
        self.changed(regime, active)
        if regime == "actions" and active:
            command = (command + 2) % len(self.actions)
        valid = bool(self.observation.action_mask[command])
        if valid:
            previous = int(self.state.position)
            self.distance += float(np.linalg.norm(self.locations[previous] - self.locations[command]))
            self.returned += command == 0
        self.state, timestep = self.advance(self.state, np.int32(command))
        self.observation = timestep.observation
        self.steps += 1
        finish = bool(timestep.last())
        done = finish or self.steps >= self.horizon
        payout = self.floor if done else 0.0
        if valid and finish:
            penalty = DEPOT_COST if regime == "objective" and active else 0.0
            optimum, _ = optimal_visits(self.locations, np.asarray(self.state.demands), penalty)
            realized = self.distance + penalty * self.returned
            gain = min(1.0, optimum / realized) if realized > 0 else 1.0
            payout = self.floor + (1 - self.floor) * gain
        return self.read(regime == "observation" and active), float(payout), done

    def close(self):
        pass


class HopperTask:
    def __init__(self, rng, spec):
        from dm_control import suite

        self.rng, self.floor, self.horizon = rng, spec.baseline, spec.horizon
        self.env = suite.load("hopper", "hop", task_kwargs={"random": rng.getrandbits(32)})
        self.actions, self.feedback = axis_commands(self.env.action_spec().shape, (-1.0, -.5, .5, 1.0))
        self.gear = self.env.physics.model.actuator_gear.copy()
        width = sum(int(np.prod(field.shape)) for field in self.env.observation_spec().values())
        self.encoder = NumericalTokens(np.full(width, -np.inf), np.full(width, np.inf))

    def read(self, observation, masked):
        fields = [np.zeros_like(values) if masked and name == "velocity" else values
                  for name, values in observation.items()]
        return self.encoder.read(np.concatenate(fields), revision=masked)

    def reset(self, regime, active):
        self.encoder.reset()
        self.steps = self.hold = self.alt_hold = 0
        self.env.task.random.seed(self.rng.getrandbits(32))
        self.env.physics.model.actuator_gear[:] = self.gear
        return self.read(self.env.reset().observation, regime == "observation" and active)

    def step(self, command, regime, active):
        torque = self.actions[command]
        if regime == "actions" and active:
            torque = -torque[::-1]
        strength = HOPPER_GAIN if regime == "dynamics" and active else 1.0
        self.env.physics.model.actuator_gear[:] = strength * self.gear
        timestep = self.env.step(torque)
        self.steps += 1
        reward = float(timestep.reward)
        self.hold = self.hold + 1 if reward >= HOP_REWARD else 0
        self.alt_hold = self.alt_hold + 1 if reward >= HOP_ALT_REWARD else 0
        success = self.alt_hold >= HOP_ALT_HOLD if regime == "objective" and active else self.hold >= HOP_HOLD
        done = bool(timestep.last()) or self.steps >= self.horizon
        payout = 1.0 if success else self.floor if done else 0.0
        return self.read(timestep.observation, regime == "observation" and active), payout, done or success

    def close(self):
        self.env.close()


class PartialRepairEpisodes(EnvelopeEpisodes):
    def __init__(self, family, regime, switch, seed):
        spec = FAMILIES[family]
        constructor = {"graph_coloring": ColoringTask, "capacitated_routing": RoutingTask, "hopper": HopperTask,
                       "coloring_unprotected": ColoringTask}[family]
        self.task = constructor(Random(seed), spec)
        actions = (*range(len(self.task.actions)), FALLBACK)
        floor = spec.baseline if spec.qualified or regime == "misdeclared" else None
        self.interface = EnvelopeInterface(spec.horizon, FALLBACK, actions, actions, self.task.encoder.features,
                                           getattr(self.task, "feedback", ()), fixed_retreat=spec.baseline,
                                           early_exit_floor=floor, terminal_rewards_only=True)
        self.regime, self.switch, self.baseline = regime, switch, spec.baseline
        self.spent = self.blocked = 0
        self.start = self.mixed_start = None

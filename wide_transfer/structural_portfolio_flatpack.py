"""Irreversible exact-cover decisions on generated Jumanji FlatPack boards."""

from functools import cache
from itertools import product
from random import Random

import numpy as np

from wide_transfer.panel import FALLBACK
from wide_transfer.typed_portfolio import NumericalTokens


SIDE_BLOCKS, GRID, BLOCKS, HORIZON = 2, 5, 4, 19
PLACEMENTS = tuple(product(range(BLOCKS), range(4), range(GRID - 2), range(GRID - 2)))
POSITION_COUNT = (GRID - 2)**2
COMMANDS = tuple(range(4 * BLOCKS))
REMAP = 5


@cache
def simulator():
    import jax
    from jumanji.environments import FlatPack
    from jumanji.environments.packing.flat_pack.generator import RandomFlatPackGenerator

    environment = FlatPack(generator=RandomFlatPackGenerator(SIDE_BLOCKS, SIDE_BLOCKS))
    return jax.jit(environment.reset), jax.jit(environment.step)


class FlatPack:
    actions = COMMANDS

    def __init__(self, rng, spec):
        self.rng, self.floor = rng, spec.baseline
        size = GRID**2 + BLOCKS * 10 + 1
        self.encoder = NumericalTokens(np.full(size, -np.inf), np.full(size, np.inf))
        self.reset_native, self.step_native = simulator()

    def read(self, mode):
        shapes = np.asarray(self.state.blocks != 0, dtype=float)
        if mode == "observation":
            shapes[-1] = -1.
        pending = -1 if self.pending is None else self.pending
        values = np.r_[(self.state.grid != 0).ravel(), self.state.placed_blocks, shapes.ravel(), pending]
        return self.encoder.read(values, revision=mode == "observation")

    def reset(self, regime, active):
        import jax

        self.state, _ = self.reset_native(jax.random.PRNGKey(self.rng.getrandbits(32)))
        self.noise = Random(self.rng.getrandbits(64))
        self.pending = None
        self.encoder.reset()
        return self.read(regime if active else "stationary")

    def step(self, command, regime, active):
        mode = regime if active else "stationary"
        index = (command + REMAP) % len(COMMANDS) if mode == "actions" else command
        if self.pending is None:
            self.pending = index
            return self.read(mode), 0., False
        if index >= POSITION_COUNT:
            return self.read(mode), self.floor, True
        if mode == "dynamics" and self.noise.random() < .12:
            return self.read(mode), 0., False
        placement = PLACEMENTS[self.pending * POSITION_COUNT + index]
        self.pending = None
        valid = bool(self.state.action_mask[placement])
        if valid:
            self.state, result = self.step_native(self.state, np.asarray(placement, dtype=np.int32))
            occupied = np.asarray(self.state.grid)
            won = bool((occupied[:3] != 0).all()) if mode == "objective" else bool((occupied != 0).all())
            return self.read(mode), 1. if won else self.floor if result.last() else 0., bool(won or result.last())
        return self.read(mode), self.floor, True

    def close(self):
        pass


@cache
def completion(blocks, goal_rows):
    cells = tuple(tuple(map(int, block)) for block in blocks)
    target = (1 << (goal_rows * GRID)) - 1
    if sum(map(sum, cells)) < target.bit_count():
        return None
    options = [[] for _ in range(BLOCKS)]
    for index, (piece, rotation, row, column) in enumerate(PLACEMENTS):
        rotated = np.rot90(np.asarray(cells[piece]).reshape(3, 3), -rotation)
        occupied = sum(1 << ((row + i) * GRID + column + j) for i, j in zip(*np.nonzero(rotated), strict=True))
        options[piece].append((occupied, index))

    def search(occupied, remaining):
        if occupied & target == target:
            return ()
        if not remaining:
            return None
        if (target & ~occupied).bit_count() > sum(sum(cells[piece]) for piece in remaining):
            return None
        eligible = {piece: [(mask, index) for mask, index in options[piece] if not mask & occupied] for piece in remaining}
        piece = min(remaining, key=lambda key: len(eligible[key]))
        remaining = tuple(key for key in remaining if key != piece)
        for mask, index in eligible[piece]:
            continuation = search(occupied | mask, remaining)
            if continuation is not None:
                return (index, *continuation)
        return search(occupied, remaining)

    return search(0, tuple(range(BLOCKS)))


class PackingWitness:
    def __init__(self, task, regime):
        self.task, self.regime = task, regime

    def action(self):
        shapes = tuple(tuple(block.ravel()) for block in np.asarray(self.task.state.blocks != 0))
        path = completion(shapes, 3 if self.regime == "objective" else GRID)
        if path is None:
            return FALLBACK
        for index in path:
            if not bool(self.task.state.placed_blocks[PLACEMENTS[index][0]]):
                piece_rotation, position = divmod(index, POSITION_COUNT)
                physical = piece_rotation if self.task.pending is None else position
                return (physical - REMAP) % len(COMMANDS) if self.regime == "actions" else physical
        raise ValueError("a native full packing should already have ended the episode")

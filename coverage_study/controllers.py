"""Table controllers: the reference points, the known-coverage agents and the rule learner's policies."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import tasks
from .tasks import COMMANDS, COMMIT, CUE, KEEP, LOTS, MAX_LIVE, READING, SYMBOLS


class Table(NamedTuple):
    """Indexed by public cue name. `commit` is indexed by the readings held for the committed lot."""

    measure: jax.Array    # cue -> action
    commit: jax.Array     # cue x history code -> action


class Memory(NamedTuple):
    slot: jax.Array       # slot of the latest measurement
    codes: jax.Array      # per slot, readings so far in base SYMBOLS+1, where 0 is no reading


def histories(family):
    return (SYMBOLS+1)**family.queries


def start():
    return Memory(jnp.asarray(0), jnp.zeros(MAX_LIVE, int))


def remember(memory, observation):
    """Attach each reading to the latest measured slot. Forget a slot after its commitment."""
    kind, _, slot, symbol = observation
    codes = jnp.where(kind == READING, memory.codes.at[memory.slot].set(memory.codes[memory.slot]*(SYMBOLS+1)+symbol+1),
                      memory.codes)
    return Memory(jnp.where(kind == CUE, slot, memory.slot), codes)


def act(table, memory, observation, _key=None):
    kind, cue, slot, _ = observation
    memory = remember(memory, observation)
    action = jnp.where(kind == CUE, table.measure[cue],
                       jnp.where(kind == COMMIT, table.commit[cue, memory.codes[slot]], KEEP))
    codes = jnp.where(kind == COMMIT, memory.codes.at[slot].set(0), memory.codes)
    return Memory(memory.slot, codes), action


def full_code(family):
    """History code of every complete symbol sequence, in the order used by Family.law."""
    codes = jnp.zeros(SYMBOLS**family.queries, int)
    for place in range(family.queries-1, -1, -1):
        codes = codes*(SYMBOLS+1)+jnp.arange(SYMBOLS**family.queries)//SYMBOLS**place % SYMBOLS+1
    return codes


def known(family, task, coverage, guess=True):
    """Follow the first `coverage` rules exactly. Elsewhere guess or abstain."""
    rule = jnp.zeros(LOTS, int).at[task.symbol].set(task.rule_of_cue)
    covered = rule < coverage
    default = COMMANDS[0] if guess else KEEP
    bits = jnp.asarray(family.oracle)[None] ^ task.polarity[rule][:, None]
    commit = jnp.full((LOTS, histories(family)), default)
    commit = commit.at[:, full_code(family)].set(jnp.where(covered[:, None], COMMANDS[0]+bits, default))
    return Table(jnp.where(covered, task.measure[rule], KEEP), commit)


def constant(family, command):
    return Table(jnp.zeros(LOTS, int), jnp.full((LOTS, histories(family)), command))


@partial(jax.jit, static_argnums=(0, 4))
def evaluate(family, task, table, key, episodes):
    """Gain, commitments and delivered readings per episode."""
    def one(episode):
        state, _, _ = tasks.rollout(family, task, episode, start(), lambda m, o, k: act(table, m, o, k))
        return state.credit, state.correct, state.acquired, state.cue
    return jax.vmap(one)(jax.random.split(key, episodes))

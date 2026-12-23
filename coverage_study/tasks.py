"""Episodes whose rule demand changes while everything else stays fixed.

An episode has LOTS independent decisions. In each one the agent sees a cue, takes the
measuring action that this cue requires, receives a delayed reading, and later commits.
A *rule* is a measuring action plus the polarity that maps readings to the correct command.
`demand` is the number of independent rules. The lots, horizon, random draws and payoff
are the same at every demand.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


LOTS, SYMBOLS = 12, 4
DEMANDS = 1, 2, 3, 4, 6, 12
KEEP, MEASURES, COMMANDS = 0, (1, 2, 3, 4), (1, 2)
ACTIONS = 5
BLANK, CUE, READING, COMMIT = range(4)
MAX_DELAY, GAP, MAX_LIVE = 2, 3, 3
FEATURES = 4+LOTS+MAX_LIVE+SYMBOLS


@dataclass(frozen=True)
class Family:
    """An evidence law and a timetable.

    `evidence[bit]` lists (sequence of symbols, probability) for one lot. Every sequence has
    one symbol per measurement. `live` lots are open at once. `pad` steps of idle time are
    placed at random before each block's measurements.
    """

    name: str
    split: str
    evidence: tuple
    live: int = 1
    pad: int = 0
    author: str = 'project'

    @cached_property
    def queries(self):
        return len(self.evidence[0][0][0])

    @cached_property
    def block(self):
        return self.pad+GAP*self.live*self.queries+self.live

    @cached_property
    def horizon(self):
        return self.block*(LOTS//self.live)

    @cached_property
    def law(self):
        """P(sequence | bit) over every possible symbol sequence."""
        table = np.zeros((2, SYMBOLS**self.queries))
        for bit in range(2):
            for sequence, probability in self.evidence[bit]:
                table[bit, encode(sequence)] += probability
        return table

    @cached_property
    def accuracy(self):
        """Chance that a controller with every reading and every rule commits correctly."""
        return float(self.law.max(0).sum()/2)

    @cached_property
    def payoff(self):
        """Credit for a correct and a wrong commitment.

        Not committing pays 0. These values make guessing worth 1/2 and full information
        worth 1 in every family, whatever its noise.
        """
        correct = self.accuracy/(2*self.accuracy-1)
        return correct, 1-correct

    @cached_property
    def oracle(self):
        """The more likely bit after each complete symbol sequence."""
        return (self.law[1] > self.law[0]).astype(int)


def encode(sequence):
    code = 0
    for symbol in sequence:
        code = code*SYMBOLS+symbol
    return code


def independent(accuracy, queries):
    """Repeated reports of the bit with independent errors."""
    def law(bit):
        return tuple((sequence, float(np.prod([accuracy if s == bit else 1-accuracy for s in sequence])))
                     for sequence in product((0, 1), repeat=queries))
    return law(0), law(1)


class Instance(NamedTuple):
    """One task instance. Rules are drawn once and stay fixed while an agent learns."""

    rule_of_cue: jax.Array   # which rule each cue follows
    measure: jax.Array       # the measuring action of each rule
    polarity: jax.Array      # whether each rule flips the reading
    symbol: jax.Array        # the public name of each cue
    cues: jax.Array          # how many distinct cues occur


def instance(key, rules, cues=None):
    """Draw all LOTS rules at any demand and use the first `rules` of them.

    `cues` defaults to one cue per rule. The surface control sets rules=1, cues=LOTS.
    """
    cues = rules if cues is None else cues
    first, second, third = jax.random.split(key, 3)
    return Instance(jnp.arange(LOTS) % rules, jax.random.randint(first, (LOTS,), 1, 1+len(MEASURES)),
                    jax.random.randint(second, (LOTS,), 0, 2), jax.random.permutation(third, LOTS),
                    jnp.asarray(cues))


class State(NamedTuple):
    age: jax.Array
    cue: jax.Array        # per lot
    bit: jax.Array        # per lot, after polarity: the correct command
    lot: jax.Array        # per step, lot shown by a cue or commit event
    kind: jax.Array       # per step, scheduled public event
    order: jax.Array      # per step, index of the measurement within its lot
    delay: jax.Array      # per step
    symbols: jax.Array    # lot x measurement
    arrival: jax.Array    # per step, delivered symbol or -1
    credit: jax.Array
    acquired: jax.Array   # per lot, number of delivered readings
    correct: jax.Array    # per lot, -1 no commitment, 0 wrong, 1 right


def _schedule(family, key):
    """Random idle time and measurement order. Demand plays no part in the timetable."""
    blocks = LOTS//family.live
    probes = family.live*family.queries
    first, second, third = jax.random.split(key, 3)
    start = jax.random.randint(first, (blocks,), 0, family.pad+1)
    owners = jnp.tile(jnp.repeat(jnp.arange(family.live), family.queries), (blocks, 1))
    owners = jax.vmap(jax.random.permutation)(jax.random.split(second, blocks), owners)
    order = jnp.sum(jnp.tril(owners[:, :, None] == owners[:, None, :], -1), -1)
    closing = jax.vmap(lambda k: jax.random.permutation(k, family.live))(jax.random.split(third, blocks))
    base = jnp.arange(blocks)[:, None]
    times = base*family.block+start[:, None]+GAP*jnp.arange(probes)[None]
    commits = (base+1)*family.block-family.live+jnp.arange(family.live)[None]
    lot = jnp.zeros(family.horizon, int).at[times].set(base*family.live+owners)
    lot = lot.at[commits].set(base*family.live+closing)
    kind = jnp.zeros(family.horizon, int).at[times].set(CUE).at[commits].set(COMMIT)
    return lot, kind, jnp.zeros(family.horizon, int).at[times].set(order)


def reset(family, task, key):
    keys = jax.random.split(key, 6)
    lot, kind, order = _schedule(family, keys[0])
    cue = jax.random.permutation(keys[1], LOTS) % task.cues
    latent = jax.random.randint(keys[2], (LOTS,), 0, 2)
    cumulative = jnp.asarray(np.cumsum(family.law, 1))
    drawn = jax.random.uniform(keys[3], (LOTS,))
    code = jnp.minimum(jnp.sum(drawn[:, None] >= cumulative[latent], 1), cumulative.shape[1]-1)
    powers = SYMBOLS**jnp.arange(family.queries-1, -1, -1)
    delay = jax.random.randint(keys[4], (family.horizon,), 1, MAX_DELAY+1)
    state = State(jnp.asarray(0), cue, latent ^ task.polarity[task.rule_of_cue[cue]], lot, kind, order, delay,
                  code[:, None]//powers % SYMBOLS, -jnp.ones(family.horizon+MAX_DELAY+1, int),
                  jnp.asarray(0.), jnp.zeros(LOTS, int), -jnp.ones(LOTS, int))
    return state, observe(family, task, state)


def observe(family, task, state):
    """Public fields: event kind, cue name, slot within the block, reading. -1 is absent."""
    age = jnp.minimum(state.age, family.horizon-1)
    kind, lot, symbol = state.kind[age], state.lot[age], state.arrival[state.age]
    shown = kind != BLANK
    return jnp.stack([jnp.where(shown, kind, jnp.where(symbol >= 0, READING, BLANK)),
                      jnp.where(shown, task.symbol[state.cue[lot]], -1),
                      jnp.where(shown, lot % family.live, -1),
                      jnp.where(shown, -1, symbol)])


def features(observation):
    kind, cue, slot, symbol = jnp.moveaxis(observation, -1, 0)
    return jnp.concatenate([jax.nn.one_hot(kind, 4), jax.nn.one_hot(cue, LOTS),
                            jax.nn.one_hot(slot, MAX_LIVE), jax.nn.one_hot(symbol, SYMBOLS)], -1)


def step(family, task, state, action, free=False):
    """`free` delivers every reading whatever the agent does. It isolates memory from acquisition."""
    age = state.age
    kind, lot = state.kind[age], state.lot[age]
    produced = (kind == CUE) & (free | (action == task.measure[task.rule_of_cue[state.cue[lot]]]))
    target = age+state.delay[age]
    arrival = state.arrival.at[target].set(jnp.where(produced, state.symbols[lot, state.order[age]], state.arrival[target]))
    commits = (kind == COMMIT) & ((action == COMMANDS[0]) | (action == COMMANDS[1]))
    right = action-COMMANDS[0] == state.bit[lot]
    good, bad = family.payoff
    credit = state.credit+jnp.where(commits, jnp.where(right, good, bad), 0.)/LOTS
    correct = state.correct.at[lot].set(jnp.where(commits, right.astype(int), state.correct[lot]))
    state = state._replace(age=age+1, arrival=arrival, credit=credit, correct=correct,
                           acquired=state.acquired.at[lot].add(produced))
    done = state.age == family.horizon
    return state, observe(family, task, state), jnp.where(done, credit, 0.), done


def rollout(family, task, key, start, act, free=False):
    """Run one episode of a policy `act(memory, observation, key) -> memory, action`."""
    key, opening = jax.random.split(key)
    state, observation = reset(family, task, opening)

    def advance(carry, step_key):
        state, observation, memory = carry
        memory, action = act(memory, observation, step_key)
        following, seen, reward, _ = step(family, task, state, action, free)
        return (following, seen, memory), (observation, action, reward)

    (state, _, memory), trace = jax.lax.scan(advance, (state, observation, start), jax.random.split(key, family.horizon))
    return state, memory, trace

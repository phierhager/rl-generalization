"""The original readout learner with its rule limit exposed as a parameter.

Ported from `wide_transfer/acquired_readout_roles.py` and `repeated_readout_evidence.py` on the
online study branch, where the limit is the constant MAX_ROLES = 2. The steps are unchanged:
survey cue and action pairs, keep at most `limit` producers, then fit commitments from
randomised commands and one return per episode. Protection, audits and repair are left out.
Two adaptations are needed here. Reading tokens are tagged with the cue that produced them,
since all cues share one reading alphabet. The commitment fit gets more episodes, so that the
rule limit and not estimation noise decides the result.
"""

import argparse
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from confirmatory.study import write_csv
from . import controllers, families, freeze, tasks
from .controllers import Table
from .tasks import COMMANDS, DEMANDS, KEEP, LOTS, MEASURES, READING


LIMITS = 1, 2, 3, 4, 6
SURVEY_EPISODES, FIT_EPISODES, PENALTY, THRESHOLD = 4, 4096, .5, .002


@dataclass(frozen=True)
class Role:
    cue: int
    command: int
    delays: tuple
    tokens: tuple


def select(candidates, limit):
    """The original selection rule: most distinct readings first, one producer per cue and token."""
    roles, cues, tokens = [], set(), set()
    for role in sorted(candidates, key=lambda r: (-len(r.tokens), r.cue, r.command)):
        if len(roles) == limit:
            break
        if role.cue not in cues and tokens.isdisjoint(role.tokens):
            roles.append(role)
            cues.add(role.cue)
            tokens.update(role.tokens)
    return tuple(roles)


def survey(family, task, key):
    """Try each measuring action at each cue in a few episodes. Keep pairs that always give a reading."""
    candidates = []
    present = sorted(int(name) for name in np.asarray(task.symbol)[:int(task.cues)])
    for index, (cue, command) in enumerate((c, a) for c in present for a in MEASURES):
        table = controllers.constant(family, KEEP)._replace(measure=jnp.zeros(LOTS, int).at[cue].set(command))
        observations = np.asarray(trace(family, task, table, jax.random.fold_in(key, index), SURVEY_EPISODES))
        seen = observations[..., 0] == READING
        if seen.any(1).all():
            tokens = tuple(sorted({(cue, int(s)) for s in np.unique(observations[..., 3][seen])}))
            candidates.append(Role(cue, command, tuple(range(1, tasks.MAX_DELAY+1)), tokens))
    return candidates, len(present)*len(MEASURES)*SURVEY_EPISODES


@partial(jax.jit, static_argnums=(0, 4))
def trace(family, task, table, key, episodes):
    def one(episode):
        return tasks.rollout(family, task, episode, controllers.start(),
                             lambda m, o, k: controllers.act(table, m, o, k))[2][0]
    return jax.vmap(one)(jax.random.split(key, episodes))


@partial(jax.jit, static_argnums=0)
def randomised(family, task, table, covered, key):
    """Episodes with random commands at covered cues, counted by (cue, history, command)."""
    codes = controllers.histories(family)

    def one(episode):
        def act(memory, observation, key):
            before = controllers.remember(memory[0], observation)
            after, action = controllers.act(table, memory[0], observation)
            kind, cue, slot, _ = observation
            choice = jax.random.randint(key, (), 0, 2)
            active = (kind == tasks.COMMIT) & covered[cue]
            action = jnp.where(active, COMMANDS[0]+choice, action)
            cell = cue*codes*2+before.codes[slot]*2+choice
            counts = memory[1].at[cell].add(active)
            return (after, counts), action

        state, (_, counts), _ = tasks.rollout(family, task, episode, (controllers.start(), jnp.zeros(LOTS*codes*2)), act)
        return counts, state.credit

    return jax.vmap(one)(jax.random.split(key, FIT_EPISODES))


def commitments(family, task, table, covered, key):
    """Regress the return on (cue, history, command) and keep the better command."""
    codes = controllers.histories(family)
    counts, returns = randomised(family, task, table, covered, key)
    counts = np.asarray(counts)
    used = np.flatnonzero(counts.any(0))
    commit = np.asarray(table.commit).copy()
    if len(used):
        design = counts[:, used]-counts[:, used].mean(0)
        returns = np.asarray(returns)
        effects = np.linalg.solve(design.T@design+PENALTY*np.eye(len(used)), design.T@(returns-returns.mean()))
        best = {}
        for cell, effect in zip(used, effects, strict=True):
            context, choice = divmod(int(cell), 2)
            if effect > best.get(context, (THRESHOLD, None))[0]:
                best[context] = effect, choice
        for context, (_, choice) in best.items():
            commit[divmod(context, codes)] = COMMANDS[0]+choice
    return table._replace(commit=jnp.asarray(commit))


def learn(family, task, limit, key, guess):
    """Return the learned table, the chosen producers and the interactions used."""
    first, second = jax.random.split(key)
    candidates, episodes = survey(family, task, first)
    roles = select(candidates, limit)
    default = COMMANDS[0] if guess else KEEP
    measure = np.zeros(LOTS, int)
    for role in roles:
        measure[role.cue] = role.command
    table = Table(jnp.asarray(measure), jnp.full((LOTS, controllers.histories(family)), default))
    table = commitments(family, task, table, jnp.asarray(measure > 0), second)
    return table, roles, (episodes+FIT_EPISODES)*family.horizon


def run(family, seeds, demands=DEMANDS, limits=LIMITS):
    rows = []
    for seed in range(seeds):
        key = jax.random.fold_in(jax.random.key(20273), seed)
        for demand in demands:
            task = tasks.instance(jax.random.fold_in(key, 1), demand)
            for limit in limits:
                for guess in (False, True):
                    table, roles, used = learn(family, task, limit, jax.random.fold_in(key, 2), guess)
                    gains = np.asarray(controllers.evaluate(family, task, table, jax.random.fold_in(key, 3), 1024)[0])
                    covered = min(limit, demand)/demand
                    rows.append(dict(agent=f'rule_limit_{limit}', family=family.name, split=family.split, demand=demand,
                                     seed=seed, limit=limit, guess=int(guess), chosen=len(roles), gain=float(gains.mean()),
                                     error=float(gains.std()/len(gains)**.5), interactions=used, final=1,
                                     expected=(1+covered)/2 if guess else covered))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('development', 'calibration', 'heldout'))
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.split == 'heldout':
        freeze.require_predictions()
    args.output.mkdir(parents=True, exist_ok=True)
    for chosen in families.split(args.split):
        results = run(chosen, args.seeds)
        write_csv(args.output/f'rule_learner-{chosen.name}.csv', results)
        print(chosen.name, 'largest distance from the expected gain:',
              f"{max(abs(row['gain']-row['expected']) for row in results):.3f}", flush=True)

"""Train one agent on many cells at once. A cell is a demand level and a seed."""

import argparse
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from confirmatory.study import read_json, write_csv, write_json
from . import agents, families, freeze, tasks
from .agents import AGENTS, configurations
from .tasks import DEMANDS, LOTS


CLIP, VALUE_WEIGHT, NORM = .2, .5, .5
CHECKPOINT_EPISODES, FINAL_EPISODES = 256, 1024
PILOT_SEEDS, SEEDS, TUNING_DEMANDS = 3, 10, (1, 2)
SURFACE = 'surface'


def checkpoints(updates):
    """A grid that contains the budget per rule, updates/demand, for every demand."""
    points = {round(updates/d) for d in DEMANDS} | {round(updates*2**(-k/2)) for k in range(13)}
    return tuple(sorted(point for point in points if point >= 1))


def joined(observation, previous):
    return jnp.concatenate([tasks.features(observation), jax.nn.one_hot(previous, tasks.ACTIONS)], -1)


def play(agent, family, task, params, key, episodes, explore, epsilon=0.):
    """Collect whole episodes. Without exploration the agent takes its best action."""
    def act(memory, observation, key):
        inner, previous = memory
        x = joined(observation, previous)
        inner, scores, value = agents.step(agent, params, inner, x)
        best = jnp.argmax(scores)
        action = best
        if explore and agent.algorithm == 'ppo':
            action = jax.random.categorical(key, scores)
        elif explore:
            first, second = jax.random.split(key)
            action = jnp.where(jax.random.uniform(first) < epsilon, jax.random.randint(second, (), 0, tasks.ACTIONS), best)
        return (inner, action), (action, x, jax.nn.log_softmax(scores)[action], value)

    def episode(key):
        key, opening = jax.random.split(key)
        state, observation = tasks.reset(family, task, opening)

        def advance(carry, key):
            state, observation, memory = carry
            memory, (action, x, chance, value) = act(memory, observation, key)
            state, observation, reward, _ = tasks.step(family, task, state, action, agent.free)
            return (state, observation, memory), dict(x=x, action=action, chance=chance, value=value, reward=reward)

        opening = state, observation, (agents.start(agent, family.horizon), jnp.asarray(-1))
        (state, _, _), trace = jax.lax.scan(advance, opening, jax.random.split(key, family.horizon))
        return state, trace

    return jax.vmap(episode)(jax.random.split(key, episodes))


def advantages(agent, trace):
    """Undiscounted GAE for PPO."""
    def back(carry, row):
        gap, following = carry
        gap = row['reward']+following-row['value']+agent.trace*gap
        return (gap, row['value']), gap

    def one(trace):
        return jax.lax.scan(back, (0., 0.), dict(reward=trace['reward'], value=trace['value']), reverse=True)[1]
    return jax.vmap(one)(trace)


def ppo_loss(agent, params, batch):
    scores, values = jax.vmap(partial(agents.sequence, agent, params))(batch['x'])
    chances = jax.nn.log_softmax(scores)
    chance = jnp.take_along_axis(chances, batch['action'][..., None], -1)[..., 0]
    ratio = jnp.exp(chance-batch['chance'])
    advantage = batch['advantage']
    advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
    policy = -jnp.minimum(ratio*advantage, jnp.clip(ratio, 1-CLIP, 1+CLIP)*advantage).mean()
    value = .5*jnp.square(values-batch['target']).mean()
    entropy = -(jnp.exp(chances)*chances).sum(-1).mean()
    return policy+VALUE_WEIGHT*value-agent.entropy*entropy


def q_loss(agent, params, batch):
    scores, _ = jax.vmap(partial(agents.sequence, agent, params))(batch['x'])
    chosen = jnp.take_along_axis(scores, batch['action'][..., None], -1)[..., 0]
    return .5*jnp.square(chosen-batch['target']).mean()


def q_targets(agent, params, trace):
    """Watkins-style Q(lambda) returns. The trace is cut after an exploratory action."""
    scores, _ = jax.vmap(partial(agents.sequence, agent, params))(trace['x'])
    best = scores.max(-1)
    greedy = trace['action'] == scores.argmax(-1)

    def back(following, row):
        value, next_best, next_greedy = following
        value = row['reward']+jnp.where(next_greedy, agent.trace*value+(1-agent.trace)*next_best, next_best)
        return (value, row['best'], row['greedy']), value

    def one(reward, best, greedy):
        return jax.lax.scan(back, (0., 0., False), dict(reward=reward, best=best, greedy=greedy), reverse=True)[1]
    return jax.vmap(one)(trace['reward'], best, greedy)


def learner(agent, family, updates):
    optimiser = optax.chain(optax.clip_by_global_norm(NORM),
                            optax.adam(optax.linear_schedule(agent.rate, .1*agent.rate, updates*agent.epochs*agent.minibatches),
                                       eps=1e-5))

    def update(task, carry, inputs):
        params, state = carry
        index, key = inputs
        first, second = jax.random.split(key)
        epsilon = jnp.maximum(.05, 1-index/(.5*updates))
        _, trace = play(agent, family, task, params, first, agent.envs, True, epsilon)
        if agent.algorithm == 'ppo':
            advantage = advantages(agent, trace)
            batch = dict(trace, advantage=advantage, target=advantage+trace['value'])
        else:
            batch = dict(trace, target=q_targets(agent, params, trace))
        loss = partial(ppo_loss if agent.algorithm == 'ppo' else q_loss, agent)

        def minibatch(carry, chosen):
            params, state = carry
            gradient = jax.grad(loss)(params, jax.tree.map(lambda x: x[chosen], batch))
            change, state = optimiser.update(gradient, state, params)
            return (optax.apply_updates(params, change), state), None

        order = jax.vmap(lambda k: jax.random.permutation(k, agent.envs))(jax.random.split(second, agent.epochs))
        return jax.lax.scan(minibatch, (params, state), order.reshape(agent.epochs*agent.minibatches, -1))[0], None

    def begin(key):
        params = agents.init(agent, key)
        return params, optimiser.init(params)

    return begin, update


def measure(agent, family, task, params, key, episodes):
    state, _ = play(agent, family, task, params, key, episodes, False)
    committed = (state.correct >= 0).mean()
    seen = state.acquired == family.queries
    return dict(gain=state.credit.mean(), error=state.credit.std()/episodes**.5, committed=committed, acquired=seen.mean())


def train(name, agent, family, cells, updates, batch=0):
    """Return one learning curve per cell. `batch` limits how many cells share the device."""
    begin, update = learner(agent, family, updates)
    points = checkpoints(updates)

    def setup(rules, cues, seed):
        # The rules of a seed do not depend on demand, so cells with one seed are paired.
        key = jax.random.fold_in(jax.random.key(20270), seed)
        return tasks.instance(jax.random.fold_in(key, 1), rules, cues), begin(jax.random.fold_in(key, 2))

    @partial(jax.jit, static_argnums=2)
    def segment(tasks_, carry, length, done, seeds):
        def one(task, carry, seed):
            key = jax.random.fold_in(jax.random.fold_in(jax.random.key(20271), seed), done)
            return jax.lax.scan(partial(update, task), carry, (done+jnp.arange(length), jax.random.split(key, length)))[0]
        return jax.vmap(one)(tasks_, carry, seeds)

    @partial(jax.jit, static_argnums=3)
    def score(tasks_, params, seeds, episodes):
        def one(task, params, seed):
            return measure(agent, family, task, params, jax.random.fold_in(jax.random.key(20272), seed), episodes)
        return jax.vmap(one)(tasks_, params, seeds)

    rows = []
    batch = batch or len(cells)
    for offset in range(0, len(cells), batch):
        group = cells[offset:offset+batch]
        rules = jnp.array([1 if d == SURFACE else d for d, _ in group])
        cues = jnp.array([LOTS if d == SURFACE else d for d, _ in group])
        seeds = jnp.array([seed for _, seed in group])
        drawn, carry = jax.vmap(setup)(rules, cues, seeds)
        done = 0
        for point in points:
            while done < point:
                # Powers of two keep the number of compiled segment lengths small.
                length = 2**int(np.log2(point-done))
                carry = segment(drawn, carry, length, done, seeds)
                done += length
            episodes = FINAL_EPISODES if point == updates else CHECKPOINT_EPISODES
            result = {key: np.asarray(value) for key, value in score(drawn, carry[0], seeds, episodes).items()}
            for index, (demand, seed) in enumerate(group):
                rows.append(dict(agent=name, family=family.name, split=family.split, demand=demand, seed=seed,
                                 interactions=point*agent.envs*family.horizon, final=int(point == updates),
                                 **{key: float(value[index]) for key, value in result.items()}))
    return rows


def updates_for(agent, family, budget):
    return max(12, budget//(agent.envs*family.horizon))


def run(names, chosen, demands, seeds, budget, output, batch, settings):
    for name in names:
        agent = agents.Agent(**settings[name]) if name in settings else AGENTS[name]
        for family in chosen:
            path = output/f'{name}-{family.name}.csv'
            if path.exists():
                print(f'{path} exists, skipped', flush=True)
                continue
            cells = [(demand, seed) for demand in demands for seed in seeds]
            begun = time.time()
            rows = train(name, agent, family, cells, updates_for(agent, family, budget), batch)
            seconds = time.time()-begun
            total = max(row['interactions'] for row in rows)*len(cells)
            write_csv(path, rows)
            gains = {d: np.mean([r['gain'] for r in rows if r['final'] and r['demand'] == d]) for d in demands}
            print(f'{name} {family.name}: '+' '.join(f'c={d}:{g:.2f}' for d, g in gains.items())
                  + f'  {seconds:.0f}s, {total/seconds:,.0f} interactions/s', flush=True)


def tune(names, chosen, count, budget, output, batch):
    """Pick each agent's settings on development families at low demand only."""
    settings, rows = {}, []
    for name in names:
        scores = []
        for index, agent in enumerate(configurations(name, count)):
            cells = [(demand, seed) for demand in TUNING_DEMANDS for seed in range(2)]
            gains = [row['gain'] for family in chosen
                     for row in train(name, agent, family, cells, updates_for(agent, family, budget), batch) if row['final']]
            scores.append((float(np.mean(gains)), -index, agent))
            rows.append(dict(asdict(agent), agent=name, configuration=index, gain=scores[-1][0]))
            print(f'{name} configuration {index}: {scores[-1][0]:.3f}', flush=True)
        settings[name] = asdict(max(scores, key=lambda s: s[:2])[2])
    write_csv(output/'tuning.csv', rows)
    write_json(output/'settings.json', settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('tune', 'pilot', 'calibration', 'heldout'))
    parser.add_argument('--budget', type=int, required=True, help='interactions per training run')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--agents', nargs='+', default=list(AGENTS), choices=list(AGENTS))
    parser.add_argument('--families', nargs='+')
    parser.add_argument('--demands', nargs='+', type=int, choices=DEMANDS)
    parser.add_argument('--seeds', type=int)
    parser.add_argument('--batch', type=int, default=0, help='cells trained together, 0 for all')
    parser.add_argument('--configurations', type=int, default=32)
    parser.add_argument('--settings', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    name = {'tune': 'development', 'pilot': 'development'}.get(args.stage, args.stage)
    chosen = [f for f in families.split(name) if not args.families or f.name in args.families]
    if args.stage == 'tune':
        tune(args.agents, chosen, args.configurations, args.budget, args.output, args.batch)
        return
    settings = read_json(args.settings) if args.settings else {}
    if args.stage == 'heldout':
        freeze.require_predictions(args.budget, settings)
    # Every stage runs the surface control: twelve cues that share one rule.
    demands = [*(args.demands or DEMANDS), SURFACE]
    seeds = range(args.seeds or (PILOT_SEEDS if args.stage == 'pilot' else SEEDS))
    run(args.agents, chosen, demands, seeds, args.budget, args.output, args.batch, settings)


if __name__ == '__main__':
    main()

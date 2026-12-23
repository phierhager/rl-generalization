"""Standard memory agents. Every network maps features to action scores and a value."""

from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp

from . import tasks


@dataclass(frozen=True)
class Agent:
    core: str                 # gru, transformer or window
    algorithm: str = 'ppo'    # ppo or q
    free: bool = False        # readings arrive without the measuring action
    width: int = 64
    rate: float = 1e-3
    entropy: float = .03
    trace: float = .95        # GAE or Q(lambda)
    envs: int = 32
    epochs: int = 4
    minibatches: int = 4
    window: int = 4
    layers: int = 2
    heads: int = 4


AGENTS = {
    'gru_ppo': Agent('gru'),
    'transformer_ppo': Agent('transformer', rate=5e-4),
    'gru_q': Agent('gru', 'q', entropy=0.),
    'window_ppo': Agent('window'),
    'gru_ppo_free': Agent('gru', free=True),
}
STANDARD = 'gru_ppo', 'transformer_ppo', 'gru_q', 'window_ppo'
SEARCH = dict(rate=(3e-4, 5e-4, 1e-3, 2e-3), entropy=(.01, .03, .06), trace=(.9, .95, 1.), epochs=(2, 4, 8),
              width=(64, 128))


def configurations(name, count, seed=0):
    """The same number of random configurations for every agent. The first is the default."""
    keys = jax.random.split(jax.random.key(seed), count)
    options = [AGENTS[name]]
    for key in keys[1:]:
        draws = jax.random.split(key, len(SEARCH))
        chosen = {field: values[int(jax.random.randint(draw, (), 0, len(values)))]
                  for draw, (field, values) in zip(draws, SEARCH.items(), strict=True)}
        options.append(replace(AGENTS[name], **chosen))
    return options


def dense(key, inputs, outputs, scale=2**.5):
    return dict(w=jax.nn.initializers.orthogonal(scale)(key, (inputs, outputs)), b=jnp.zeros(outputs))


def apply(layer, x):
    return x@layer['w']+layer['b']


def norm(x):
    return (x-x.mean(-1, keepdims=True))/jnp.sqrt(x.var(-1, keepdims=True)+1e-5)


INPUTS = tasks.FEATURES+tasks.ACTIONS


def init(agent, key):
    keys = jax.random.split(key, 6)
    width = agent.width
    incoming = INPUTS*agent.window if agent.core == 'window' else INPUTS
    params = dict(embed=dense(keys[0], incoming, width), torso=dense(keys[1], width, width),
                  policy=dense(keys[2], width, tasks.ACTIONS, .01), value=dense(keys[3], width, 1, 1.))
    if agent.core == 'gru':
        params['core'] = dict(gates=dense(keys[4], 2*width, 2*width, 1.), candidate=dense(keys[5], 2*width, width, 1.))
    if agent.core == 'transformer':
        params['core'] = [dict(q=dense(a, width, width, 1.), k=dense(b, width, width, 1.), v=dense(c, width, width, 1.),
                               o=dense(d, width, width, 1.), up=dense(e, width, 2*width), down=dense(f, 2*width, width, 1.),
                               gates=jnp.full(2, -2.))
                          for a, b, c, d, e, f in (jax.random.split(k, 6) for k in jax.random.split(keys[4], agent.layers))]
    return params


def positions(horizon, width):
    place = jnp.arange(horizon)[:, None]/10000**(jnp.arange(0, width, 2)/width)
    return jnp.concatenate([jnp.sin(place), jnp.cos(place)], -1)


def _heads(agent, params, x):
    hidden = jnp.tanh(apply(params['torso'], x))
    return apply(params['policy'], hidden), apply(params['value'], hidden)[..., 0]


def _gru(params, memory, x):
    joined = jnp.concatenate([memory, x], -1)
    reset, update = jnp.split(jax.nn.sigmoid(apply(params['gates'], joined)), 2, -1)
    candidate = jnp.tanh(apply(params['candidate'], jnp.concatenate([reset*memory, x], -1)))
    return (1-update)*memory+update*candidate


def _split(agent, x):
    return x.reshape(*x.shape[:-1], agent.heads, agent.width//agent.heads)


def start(agent, horizon):
    if agent.core == 'gru':
        return jnp.zeros(agent.width)
    if agent.core == 'window':
        return jnp.zeros((agent.window, INPUTS))
    return jnp.asarray(0), jnp.zeros((agent.layers, 2, horizon, agent.width))


def step(agent, params, memory, x):
    """One observation at a time, for acting."""
    if agent.core == 'window':
        memory = jnp.concatenate([memory[1:], x[None]])
        return (memory, *_heads(agent, params, jnp.tanh(apply(params['embed'], memory.reshape(-1)))))
    hidden = jnp.tanh(apply(params['embed'], x))
    if agent.core == 'gru':
        memory = _gru(params['core'], memory, hidden)
        return (memory, *_heads(agent, params, memory))
    age, cache = memory
    horizon = cache.shape[2]
    hidden = hidden+positions(horizon, agent.width)[age]
    for index, layer in enumerate(params['core']):
        inputs = norm(hidden)
        cache = cache.at[index, 0, age].set(apply(layer['k'], inputs)).at[index, 1, age].set(apply(layer['v'], inputs))
        query = _split(agent, apply(layer['q'], inputs))
        scores = jnp.einsum('hd,thd->ht', query, _split(agent, cache[index, 0]))/(agent.width/agent.heads)**.5
        weights = jax.nn.softmax(jnp.where(jnp.arange(horizon) <= age, scores, -1e9))
        mixed = jnp.einsum('ht,thd->hd', weights, _split(agent, cache[index, 1])).reshape(-1)
        hidden = hidden+jax.nn.sigmoid(layer['gates'][0])*apply(layer['o'], mixed)
        hidden = hidden+jax.nn.sigmoid(layer['gates'][1])*apply(layer['down'], jax.nn.relu(apply(layer['up'], norm(hidden))))
    return ((age+1, cache), *_heads(agent, params, norm(hidden)))


def sequence(agent, params, xs):
    """A whole episode at once, for learning. Matches repeated calls to `step`."""
    if agent.core == 'window':
        padded = jnp.concatenate([jnp.zeros((agent.window-1, INPUTS)), xs])
        stacked = jnp.stack([padded[i:i+len(xs)] for i in range(agent.window)], 1).reshape(len(xs), -1)
        return _heads(agent, params, jnp.tanh(apply(params['embed'], stacked)))
    hidden = jnp.tanh(apply(params['embed'], xs))
    if agent.core == 'gru':
        def advance(memory, x):
            memory = _gru(params['core'], memory, x)
            return memory, memory
        return _heads(agent, params, jax.lax.scan(advance, jnp.zeros(agent.width), hidden)[1])
    horizon = len(xs)
    hidden = hidden+positions(horizon, agent.width)
    mask = jnp.tril(jnp.ones((horizon, horizon), bool))
    for layer in params['core']:
        inputs = norm(hidden)
        q, k, v = (_split(agent, apply(layer[name], inputs)) for name in 'qkv')
        scores = jnp.einsum('shd,thd->hst', q, k)/(agent.width/agent.heads)**.5
        weights = jax.nn.softmax(jnp.where(mask, scores, -1e9))
        mixed = jnp.einsum('hst,thd->shd', weights, v).reshape(horizon, -1)
        hidden = hidden+jax.nn.sigmoid(layer['gates'][0])*apply(layer['o'], mixed)
        hidden = hidden+jax.nn.sigmoid(layer['gates'][1])*apply(layer['down'], jax.nn.relu(apply(layer['up'], norm(hidden))))
    return _heads(agent, params, norm(hidden))

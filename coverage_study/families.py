"""Development, calibration and held-out families, and the check every family must pass."""

import argparse
import importlib.util
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import controllers, tasks
from .tasks import DEMANDS, Family, LOTS, independent


EXTERNAL = Path(__file__).parent/'external'


def correlated(accuracy, shared):
    """Three reports. With chance `shared` one common error flips the first two together."""
    def law(bit):
        rows = {}
        for common, a, b, c in np.ndindex(2, 2, 2, 2):
            chance = (shared if common else 1-shared)*np.prod([1-accuracy if e else accuracy for e in (a, b, c)])
            sequence = (bit ^ a ^ common, bit ^ b ^ common, bit ^ c)
            rows[sequence] = rows.get(sequence, 0.)+float(chance)
        return tuple(sorted(rows.items()))
    return law(0), law(1)


def referenced(accuracy):
    """The first reading (symbols 2 and 3) gives the orientation of the second."""
    return tuple(tuple(((2+o, r), .5*(accuracy if r == bit ^ o else 1-accuracy)) for o in (0, 1) for r in (0, 1))
                 for bit in (0, 1))


def graded(weights):
    """One reading with four levels of confidence."""
    return (tuple(((s,), w) for s, w in enumerate(weights)), tuple(((s,), w) for s, w in enumerate(reversed(weights))))


FAMILIES = (
    # Evidence structure of the panel that the original learner passed.
    Family('sonar', 'development', independent(.87, 3), pad=2),
    Family('suspension', 'development', referenced(.95), pad=1),
    Family('sources', 'development', correlated(.90, .06), pad=1),

    Family('single', 'calibration', independent(.95, 1), pad=3),
    Family('pair', 'calibration', independent(.92, 1), live=2, pad=2),
    Family('confidence', 'calibration', graded((.60, .30, .07, .03)), pad=5),

    # Defined before any agent was trained. At least four more must come from outside authors.
    Family('order', 'heldout', ((((0, 1), 1.),), (((1, 0), 1.),)), pad=2),
    Family('triple', 'heldout', independent(.94, 1), live=3, pad=4),
    Family('match', 'heldout', ((((0, 0), .5), ((1, 1), .5)), (((0, 1), .5), ((1, 0), .5))), pad=4),
    Family('crossed', 'heldout', referenced(.93), live=2, pad=3),
)


def external():
    """Each file in external/ defines FAMILY and was written without access to any result."""
    found = []
    for path in sorted(EXTERNAL.glob('*.py')):
        spec = importlib.util.spec_from_file_location(f'coverage_external_{path.stem}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        family = module.FAMILY
        if family.split != 'heldout' or family.author == 'project':
            raise ValueError(f'{path.name} must name its author and use the heldout split')
        found.append(family)
    return tuple(found)


def registry():
    families = {}
    for family in (*FAMILIES, *external()):
        if family.name in families:
            raise ValueError(f'duplicate family {family.name}')
        families[family.name] = family
    return families


def split(name):
    return tuple(family for family in registry().values() if family.split == name)


@partial(jax.jit, static_argnums=0)
def openings(family, task, keys):
    return jax.vmap(lambda key: tasks.reset(family, task, key)[0])(keys)


def check(family, episodes=4096, seed=0):
    """Verify the reference points and that demand changes nothing else."""
    for bit in range(2):
        if not np.isclose(family.law[bit].sum(), 1.) or (family.law[bit] < 0).any():
            raise ValueError(f'{family.name}: evidence for bit {bit} is not a distribution')
    if LOTS % family.live or not 1 <= family.live <= tasks.MAX_LIVE or not 1 <= family.queries <= 3:
        raise ValueError(f'{family.name}: unsupported timetable')
    if family.accuracy < .80:
        raise ValueError(f'{family.name}: full information must be right at least 80% of the time')
    key = jax.random.key(seed)
    rows, timetable = [], None
    for demand in DEMANDS:
        task = tasks.instance(jax.random.fold_in(key, 1), demand)
        agents = {'abstain': (controllers.constant(family, tasks.KEEP), 0.),
                  'guess': (controllers.constant(family, tasks.COMMANDS[0]), .5),
                  'full': (controllers.known(family, task, demand), 1.)}
        if demand > 1:
            agents['half'] = controllers.known(family, task, demand//2), (1+demand//2/demand)/2
        for name, (table, expected) in agents.items():
            gains = np.asarray(controllers.evaluate(family, task, table, jax.random.fold_in(key, 2), episodes)[0])
            error = 5*gains.std()/np.sqrt(episodes)+1e-6
            if abs(gains.mean()-expected) > error:
                raise ValueError(f'{family.name} demand {demand}: {name} earned {gains.mean():.4f}, expected {expected:.4f}')
            rows.append(dict(family=family.name, demand=demand, controller=name, gain=float(gains.mean()), expected=expected))
        state = openings(family, task, jax.random.split(key, 64))
        drawn = [np.asarray(x) for x in (state.kind, state.lot, state.order, state.delay, state.symbols)]
        if timetable is not None and any((a != b).any() for a, b in zip(timetable, drawn)):
            raise ValueError(f'{family.name}: the timetable or evidence depends on demand')
        timetable = drawn
        if (np.asarray(jnp.sort(state.cue, 1)) != np.sort(np.arange(LOTS) % demand)).any():
            raise ValueError(f'{family.name}: cues must be balanced')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('names', nargs='*')
    chosen = parser.parse_args().names
    for name, family in registry().items():
        if not chosen or name in chosen:
            check(family)
            print(f'{name:12} {family.split:12} {family.author:10} horizon {family.horizon:4} '
                  f'live {family.live} queries {family.queries} accuracy {family.accuracy:.3f}  ok')

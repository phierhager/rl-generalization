"""Lock the code, families, settings, budget and forecasts before any held-out run."""

from pathlib import Path

from confirmatory.study import file_hash, read_json, write_json


HERE = Path(__file__).parent
ROOT = HERE.parent
LOCK, PREDICTIONS = HERE/'lock.json', HERE/'predictions.json'
OUTSIDE_FAMILIES = 4


def sources():
    paths = [ROOT/'COVERAGE_PROTOCOL.md', HERE/'requirements.txt', PREDICTIONS, *HERE.glob('*.py'), *HERE.glob('external/*.py')]
    return {str(path.relative_to(ROOT)): file_hash(path) for path in sorted(paths)}


def ready():
    """Check that the study can be frozen, before any forecast is written."""
    from . import families

    if LOCK.exists():
        raise ValueError('the study is already frozen')
    outside = [family for family in families.split('heldout') if family.author != 'project']
    if len(outside) < OUTSIDE_FAMILIES:
        raise ValueError(f'the freeze needs {OUTSIDE_FAMILIES} families from outside authors, found {len(outside)}')


def seal(budget, settings, results):
    ready()
    write_json(LOCK, dict(budget=budget, settings=read_json(settings) if settings else {}, sources=sources(),
                          calibration={path.name: file_hash(path) for path in results}))


def require_predictions(budget=None, settings=None):
    """Refuse held-out work unless forecasts exist and nothing changed since the freeze."""
    if not LOCK.exists() or not PREDICTIONS.exists():
        raise ValueError('write the forecasts with coverage_study.predict before any held-out run')
    lock = read_json(LOCK)
    current = sources()
    changed = sorted(name for name in lock['sources'].keys() | current.keys() if lock['sources'].get(name) != current.get(name))
    if changed:
        raise ValueError(f'files changed after the freeze: {", ".join(changed)}')
    if budget is not None and (budget != lock['budget'] or settings != lock['settings']):
        raise ValueError('held-out runs must use the frozen budget and settings')
    return lock

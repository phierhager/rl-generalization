"""Compare framed policies, static binary contrasts and executed-command memory."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_action_memory as action_memory
from wide_transfer import checked_frame_memory as memory
from wide_transfer import live_event_order_external as earlier
from wide_transfer import live_frame_memory_external as disclosed
from wide_transfer import protected_frame_memory_development as original
from wide_transfer.live_event_order_external_tasks import NATIVE, NEST
from wide_transfer.panel import REGIMES


BASELINE, STATIC, ACTION = ARMS = original.COMPOSED, 'framed_static_binary_contrasts', 'framed_executed_command_memory'
NAMESPACE = 'disclosed-protected-executed-command-memory'
ENGINEERING, DRAWS = 2299199, tuple(range(2299200, 2299232))
QUERIES = original.QUERIES
ACQUIRE = original.acquire


def roster(draw, draws=1):
    conditions = [(family, law) for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    conditions.extend((NATIVE, law) for law in REGIMES)
    conditions.append((NEST, earlier.NOMINATIONS[NEST]))
    for family, law in conditions:
        for identity in range(draw, draw + draws):
            yield family, law, identity


def panel(family):
    return earlier if family in (NATIVE, NEST) else disclosed


def compare(identity):
    family, law, _ = identity
    design = panel(family)
    discoveries = {}
    floor = design.FAMILIES[family].baseline
    discovery = floor + .98 * (design.ceiling(family, law) - floor)

    def acquire(trials, capability, seed, arm):
        if arm == BASELINE:
            observation = ACQUIRE(trials, capability, seed, original.COMPOSED)
        else:
            treatment = SimpleNamespace(infer=memory.infer, bank=partial(action_memory.bank, register=arm == ACTION),
                                        Search=action_memory.search, Controller=action_memory.controller)
            with patch.object(original, 'memory', treatment):
                observation = ACQUIRE(trials, capability, seed, original.COMPOSED)
        later = observation[1]
        first = next((index for index, (_, _, raw) in enumerate(later, 1) if raw >= discovery), None)
        discoveries[arm] = dict(first_near_ceiling=first, near_ceiling_by_8=bool(first and first <= 8),
                                near_ceiling_by_16=first is not None)
        return observation

    with patch.multiple(original, NAMESPACE=NAMESPACE, ARMS=ARMS, design=design, acquire=acquire):
        rows = original.compare(identity)
    return [dict(row, **discoveries.get(row['arm'], {})) for row in rows]


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--draw', type=int, default=ENGINEERING)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, roster(args.draw)) for row in batch])

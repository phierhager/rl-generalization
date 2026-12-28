"""Replay which deployed paths were reachable under scouting and protected queries."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import checked_action_memory, checked_additive_recipe, checked_frame_memory
from wide_transfer import live_additive_recipe_external as design
from wide_transfer import live_frame_memory_path_support as base


CONTROLLERS = SimpleNamespace(Controller=(checked_frame_memory.Controller, checked_action_memory.ActionController, checked_additive_recipe.RecipePolicy))


def replay(case):
    with patch.multiple(base, design=design, memory=CONTROLLERS):
        return base.replay(case)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=4)
    args = cli.parse_args()
    with patch.object(base, 'design', design):
        selected = tuple(base.roster(args.verified_report))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, selected)))

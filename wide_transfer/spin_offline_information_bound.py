"""Bound worst-objective offline gain from matched protected trajectory evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from math import ceil, log, log1p
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as discovery
from wide_transfer import public_cue_spin_anchor_engineering as probes
from wide_transfer import public_cue_spin_external as design
from wide_transfer.study import upper_binomial


DRAWS = range(2077600, 2085792)
LOG_SIZES, REQUIRED_GAIN, TAIL = (16, 48, 128, 512), .80, .025
MODES = 'neutral', 'terminal_verification'


def trial(law, draw, verify):
    seed = f'offline-spin-objective-coupling:{draw}'
    world = design.Episodes(design.NAME, law, 0, f'{seed}:world')
    try:
        capability = world.pressure_capability()
        commands = tuple(action for action in capability.allowed_commands if action != world.interface.fallback)
        exploration = discovery.base.exploration.Nonrepeating(commands, fallback=world.interface.fallback,
                                                              seed=f'{seed}:actor')
        actor = probes.VerifyAtEnd(exploration) if verify else exploration
        return probes.assay(world, actor, include_reset=True)
    finally:
        world.close()


def source(draw):
    separated = []
    for mode in MODES:
        first, second = [trial(law, draw, mode == 'terminal_verification') for law in ('stationary', 'objective')]
        if first[0] != second[0] or (first[1] > 0. and second[1] > 0.):
            raise ValueError('coupled objective worlds must share histories and have exclusive positive gains')
        separated.append(first[1] != second[1])
    return tuple(separated)


def optimum_upper(disagreement, episodes):
    """Use a trajectory coupling and the maximum summed gain across objectives."""
    return .5 + .5 * (1. - (1. - disagreement) ** episodes)


def necessary_episodes(disagreement, target):
    if not disagreement:
        return None
    return 1 if disagreement == 1. else ceil(log(2. * (1. - target)) / log1p(-disagreement))


def report(matched):
    sample_size = len(matched)
    for mode_index, mode in enumerate(MODES):
        separated = sum(pair[mode_index] for pair in matched)
        upper = upper_binomial(separated, sample_size, TAIL)
        lower_needed = necessary_episodes(upper, REQUIRED_GAIN)
        for episodes in LOG_SIZES:
            yield dict(mode=mode, paired_resets=sample_size, reward_disagreements=separated,
                       disagreement_point=separated / sample_size, disagreement_upper=upper,
                       offline_log_size=episodes,
                       worst_objective_gain_upper=optimum_upper(upper, episodes),
                       minimum_log_size_for_target=lower_needed, target_oracle_gain=REQUIRED_GAIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=5)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        samples = list(workers.map(source, DRAWS, chunksize=32))
    write_csv(args.output, list(report(samples)))


if __name__ == '__main__':
    main()

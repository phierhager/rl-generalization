"""Compare literal and projected offline support for independently assessed policies."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_study.__main__ import read_records
from wide_transfer import interventional_motion as motion
from wide_transfer import renewal_readout_panel as task
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


def collect(law, seed, rules=()):
    world = task.Episodes(task.NATIVE, law, 0, seed)
    capability = world.pressure_capability()
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    reference = DeadlineController(task.reference(world))
    menu = tuple(command for command in capability.allowed_commands if command != reference.fallback)
    try:
        if rules:
            actor = motion.restore(reference, rules, evidence=True)
        else:
            actor = DeadlineController(motion.Uniform(menu, reference.fallback, f'log:{seed}'))
        folds, returns = ([], []), []
        for index in range(32 if rules else 16):
            episode, raw, _, verified = authenticated_reset(world, reader, actor, capability.catalogue.ordinary,
                                                              world.baseline, lambda _: world.raw)
            if not verified or raw < world.baseline:
                raise ValueError('the support comparison requires ordinary authenticated resets')
            folds[index % 2].extend(motion.transitions(episode))
            returns.append((raw-world.baseline)/(world.task.ceiling-world.baseline))
        return folds, mean(returns)
    finally:
        world.close()


def measure(row, mode):
    law = row['regime']
    seed = f"native-offline-coverage-engineering:{law}:1932955"
    fitted = live_at(row['arms'][mode]['timeline'], row['clocks'][1])
    if fitted is None:
        return None
    rules = tuples(fitted[1])
    geometry = motion.Geometry(*rules[0][0][2])
    fields = tuple(motion.Field(*code) if code else None for code in rules[0][0][3])
    logged, _ = collect(law, 'fit-offline:'+seed)
    evaluated, gain = collect(law, 'current-policy:'+seed, rules)

    def projected(observation, action):
        heading = geometry.pose(observation)[1]
        return heading, action

    def local(observation, action):
        heading, _ = projected(observation, action)
        field = fields[heading]
        return heading, action, field.value(observation) if field is not None else None

    literal = [set((before, action) for before, action, _ in fold) for fold in logged]
    exact = set.intersection(*literal)
    either = set.union(*literal)
    pose_support = set.intersection(*(set(projected(before, action) for before, action, _ in fold) for fold in logged))
    local_support = set.intersection(*(set(local(before, action) for before, action, _ in fold
                                          if fields[geometry.pose(before)[1]] is not None) for fold in logged))
    counts = Counter()
    for fold in evaluated:
        for before, action, _ in fold:
            counts['steps'] += 1
            counts['literal_both'] += (before, action) in exact
            counts['literal_either'] += (before, action) in either
            counts['pose_both'] += projected(before, action) in pose_support
            counts['field_both'] += local(before, action) in local_support
    return dict(law=law, arm=mode, draw=row['draw'], raw_gain=gain, **counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = [metric for row in read_records(args.source) if row['regime'] in REGIMES
               for arm in ('pose', 'local', 'map') if (metric := measure(row, arm)) is not None]
    write_csv(args.output, results)

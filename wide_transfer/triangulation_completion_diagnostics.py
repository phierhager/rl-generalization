"""Count completed terminal plans in authenticated protected learning replays."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import evidence_selected_control as protected
from wide_transfer import reply_composition_evaluation as study
from wide_transfer import reply_composition_external as design


FAMILY = design.tasks.TRIANGLE
COLLECT, SAMPLE = study.collect, protected.Trials.sample


def case(receipt):
    identity = receipt['family'], receipt['law'], int(receipt['draw'])
    measured = defaultdict(Counter)

    def collect(task, family, law, switch, seed, arm, *, fragment_transformations):
        def observe(trials, actor, stage):
            previous, start = len(trials.receipts), trials.world.spent
            result = SAMPLE(trials, actor, stage)
            if len(trials.receipts) > previous:
                physics = trials.world.task
                if not isinstance(physics, design.tasks.WeightedTriangulation):
                    raise ValueError('completion diagnostics are for the disclosed triangulation task')
                _, payoff, charge, verified = trials.receipts[-1]
                counts = measured[arm, stage, start >= switch]
                counts['episodes'] += 1
                counts['interactions'] += charge
                counts['verified'] += verified
                counts['made_split'] += bool(physics.chords)
                counts['completed'] += not physics.pending
                counts['positive'] += payoff > trials.floor
                counts['near_oracle'] += payoff >= trials.floor + .8 * physics.width
            return result

        with patch.object(protected.Trials, 'sample', observe):
            return COLLECT(task, family, law, switch, seed, arm, fragment_transformations=fragment_transformations)

    with patch.object(study, 'collect', collect):
        outcome = study.compare(design, identity)
    signed = (json.dumps(outcome, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if sha256(signed).hexdigest() != receipt['sha256']:
        raise ValueError('passive instrumentation changed the authenticated outcome')
    metrics = ('episodes', 'interactions', 'verified', 'made_split', 'completed', 'positive', 'near_oracle')
    return [dict(family=identity[0], law=identity[1], draw=identity[2], arm=arm, phase=stage, after_edit=after,
                 **{metric: counts[metric] for metric in metrics})
            for (arm, stage, after), counts in sorted(measured.items())]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--signed-replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with args.signed_replays.open(newline='', encoding='utf-8') as source:
        roster = [row for row in DictReader(source) if row['family'] == FAMILY and row['engineering'] == 'False']
    if len(roster) != 14 or len({(row['law'], row['draw']) for row in roster}) != 14:
        raise ValueError('expect the two previously selected scientific histories per protected law')
    with ProcessPoolExecutor(max_workers=2) as workers:
        rows = [row for batch in workers.map(case, roster) for row in batch]
    write_csv(args.output, rows)

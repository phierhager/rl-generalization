"""Recover only missing motion shards with unchanged scientific inputs."""

import argparse
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import interventional_motion as learner
from wide_transfer import interventional_motion_development as design
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_screen_study as report
from wide_transfer import sequential_readout_entry as entry
from wide_transfer.verify import ROOT


PLAN = ROOT/'wide_transfer/interventional-motion-source-recovery.json'
BASE_VERIFY = entry.verify_admission
BASE_RUN = design.run
BASE_RESET = learner.authenticated_reset


def plan():
    registered = read_json(PLAN)
    if registered['lock'] != design.lock() or not registered['missing']:
        raise ValueError('recover only the missing shards of the original motion study')
    shards = [(row['family'], row['shard']) for row in registered['missing']]
    if len(shards) != len(set(shards)) or any(not 0 <= shard < design.SHARDS[family] for family, shard in shards):
        raise ValueError('the recovery roster must select distinct original shards')
    return registered


def empty_fit_loss(audit):
    return 'entry_evidence' not in audit and audit['status'] == 'ordinary_loss'


def verify_entry(audit, *args):
    if empty_fit_loss(audit):
        # The unchanged learner stopped its fitting reset before constructing any
        # proposal. Verify the absence of an entry audit without changing its saved status.
        return BASE_VERIFY(dict(audit, status='proposal_missing'), *args)
    return BASE_VERIFY(audit, *args)


def evaluate(identity, registration):
    observed = defaultdict(list)
    current_arm = None

    def run(world, reference, seed, floor, score, arm, **kwargs):
        nonlocal current_arm
        current_arm = arm
        return BASE_RUN(world, reference, seed, floor, score, arm, **kwargs)

    def reset(world, checked, policy, mode, floor, score):
        start = checked.spent
        trial, raw, charge, verified = BASE_RESET(world, checked, policy, mode, floor, score)
        if verified and raw < floor:
            observed[current_arm].append((start, checked.spent, charge))
        return trial, raw, charge, verified

    with patch.object(design, 'run', run), patch.object(learner, 'authenticated_reset', reset):
        row = design.PANEL.case(*identity)
    if design.FAMILIES[identity[0]].qualified:
        for arm, ledger in row['arms'].items():
            claimed = [attempt['audit']['start'] for attempt in ledger['receipt']['attempts']
                       if empty_fit_loss(attempt['audit'])]
            if claimed != [end for _, end, _ in observed[arm]] or any(
                end-start != charge or charge <= 0 for start, end, charge in observed[arm]
            ):
                raise ValueError('a pre-admission loss must reproduce on its charged protected fitting reset')
    with patch.object(entry, 'verify_admission', verify_entry):
        design.validate(design.PANEL, row, identity)
    return row


def recover(family, shard, output, workers):
    selected = plan()
    if dict(family=family, shard=shard) not in selected['missing']:
        raise ValueError('the original run already has a complete source for this shard')
    with patch.object(runner, 'evaluate', evaluate):
        runner.generate(design, family, shard, output, False, workers)


def assemble(original, recovered, output):
    registered = plan()
    missing = {f"{item['family']}-{item['shard']}.jsonl.gz" for item in registered['missing']}
    first = sorted(original.rglob('*.jsonl.gz'))
    second = sorted(recovered.rglob('*.jsonl.gz'))
    if {path.name for path in second} != missing or any(path.name in missing for path in first):
        raise ValueError('combine the original successful sources with only the recovered sources')
    with TemporaryDirectory() as directory:
        root = Path(directory)
        combined, fragments = root/'combined', root/'fragments'
        for family, count in design.SHARDS.items():
            expected = {f'{family}-{shard}.jsonl.gz' for shard in range(count)}
            paths = [path for path in (*first, *second) if path.name in expected]
            if len(paths) != len(expected) or {path.name for path in paths} != expected:
                raise ValueError(f'incomplete or duplicate motion roster for {family}')
            bucket = combined/family
            bucket.mkdir(parents=True)
            for path in paths:
                copyfile(path, bucket/path.name)
                receipt = path.with_suffix('.json')
                copyfile(receipt, bucket/receipt.name)
            report.family_report(design, family, bucket, fragments)
        design.assemble(design, fragments, output)
        for path in fragments.glob('*.json'):
            copyfile(path, output/path.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    generator = operations.add_parser('recover')
    generator.add_argument('--family', required=True)
    generator.add_argument('--shard', type=int, required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--workers', type=int, default=2)
    compiler = operations.add_parser('assemble')
    compiler.add_argument('--original', type=Path, required=True)
    compiler.add_argument('--recovered', type=Path, required=True)
    compiler.add_argument('--output', type=Path, required=True)
    args = vars(parser.parse_args())
    function = dict(recover=recover, assemble=assemble)[args.pop('operation')]
    function(**args)

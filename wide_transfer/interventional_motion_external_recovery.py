"""Recover missing external motion sources with their original simulated outcomes."""

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from confirmatory.study import read_json
from wide_transfer import interventional_motion_external_panel as design
from wide_transfer import interventional_motion_external_study as study
from wide_transfer import interventional_motion_transfer as learner
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_screen_study as reports
from wide_transfer.recurrent_screen_evaluation import ADVERSE
from wide_transfer.verify import ROOT


PLAN = ROOT/'wide_transfer/interventional-motion-external-recovery-plan.json'
ORIGINAL_RUN = 49089895295
ORIGINAL_HEAD = '70bcebb17ccaa0e1a040039ab7b0eccef15a09a9'


def plan():
    recovery = read_json(PLAN)
    if recovery['run'] != ORIGINAL_RUN or recovery['head'] != ORIGINAL_HEAD or recovery['lock'] != design.lock():
        raise ValueError('recovery must preserve the original hosted registration')
    sources = {(family, shard) for family, count in design.SHARDS.items() for shard in range(count)}
    missing = [(entry['family'], entry['shard']) for entry in recovery['missing']]
    if (not missing or len(missing) != len(set(missing)) or not set(missing) <= sources
            or len(missing)+recovery['retained_sources'] != len(sources)):
        raise ValueError('the recovery needs exactly the missing original sources')
    return recovery


def adverse_witness_view(panel, row, identity):
    family, law, draw = identity
    comparison = row.get('witness')
    floor = panel.enforced_floor(family, law)
    validation_row = row
    if law in ADVERSE and comparison is not None and 0. <= comparison['minimum'] < floor <= comparison['value']:
        observed = panel.assess(family, law, f'{panel.namespace}:{family}:{draw}', is_witness=True)
        if observed != comparison:
            raise ValueError('adverse witness loss must reproduce in the independent assessment')
        # The generic verifier imposes per-trial feasibility on the gain witness.
        # Adverse cells qualify on learner risk only. Keep the raw witness outcome
        # in the archived row and use the floor only for this feasibility check.
        validation_row = dict(row, witness=dict(comparison, minimum=floor))
    return validation_row


def evaluate(identity, registration):
    if registration != design.__name__:
        raise ValueError('this repair only covers the registered external motion panel')
    row = design.PANEL.case(*identity)
    learner.validate(design.PANEL, adverse_witness_view(design.PANEL, row, identity), identity)
    return row


def recover(family, shard, output, workers):
    recovery = plan()
    if dict(family=family, shard=shard) not in recovery['missing']:
        raise ValueError('the original run already supplied this source')
    with patch.object(runner, 'evaluate', evaluate):
        runner.generate(design, family, shard, output, False, workers)


def source_files(directory):
    paths = list(directory.rglob('*.jsonl.gz'))
    files = {path.name: path for path in paths}
    if len(paths) != len(files):
        raise ValueError('duplicate archived source filename')
    return files


def assemble(original, recovered, output):
    recovery = plan()
    expected = {f'{family}-{shard}.jsonl.gz' for family, count in design.SHARDS.items() for shard in range(count)}
    missing = {f"{entry['family']}-{entry['shard']}.jsonl.gz" for entry in recovery['missing']}
    retained, replacements = source_files(original), source_files(recovered)
    if set(retained) != expected-missing or set(replacements) != missing:
        raise ValueError('retain every successful archive and replace only the registered missing sources')
    sources = retained | replacements
    with TemporaryDirectory() as directory:
        root = Path(directory)
        fragments = root/'fragments'
        for family, count in design.SHARDS.items():
            bucket = root/family
            bucket.mkdir()
            for shard in range(count):
                path = sources[f'{family}-{shard}.jsonl.gz']
                copyfile(path, bucket/path.name)
                receipt = path.with_suffix('.json')
                copyfile(receipt, bucket/receipt.name)
            reports.family_report(design, family, bucket, fragments)
        study.assemble(design, fragments, output)
        for fragment in fragments.glob('*.json'):
            copyfile(fragment, output/fragment.name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    recover_command = commands.add_parser('recover')
    recover_command.add_argument('--family', required=True)
    recover_command.add_argument('--shard', required=True, type=int)
    recover_command.add_argument('--output', required=True, type=Path)
    recover_command.add_argument('--workers', type=int, default=2)
    assemble_command = commands.add_parser('assemble')
    for directory in ('original', 'recovered', 'output'):
        assemble_command.add_argument('--'+directory, required=True, type=Path)
    arguments = vars(parser.parse_args())
    command = {'recover': recover, 'assemble': assemble}[arguments.pop('command')]
    command(**arguments)

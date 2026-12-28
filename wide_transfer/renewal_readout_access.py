"""Audit second-report access by the frozen dielectric controllers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

from confirmatory.study import write_csv
from wide_transfer import renewal_readout_panel as panel
from wide_transfer import renewal_readout_proposals as learner
from wide_transfer import renewal_readout_tasks as task
from wide_transfer import renewal_readout_transfer as study
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.persistent_event_feedback import readings
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


NAMESPACE = 'retrospective-dielectric-observation-access'
SHARDS = (0, 31, 63)
RESETS = 16
RECEIPTS = Path(__file__).with_name('renewal-readout-external-signed-source-receipts.csv')


def checked_sources(archives):
    with RECEIPTS.open(newline='') as stream:
        sources = {int(row['shard']): row for row in DictReader(stream)
                   if row['family'] == panel.CONTINUOUS and row['engineering'] == 'False'}
    for shard in SHARDS:
        proof = sources[shard]
        name = f'{panel.CONTINUOUS}-{shard}'
        archive_path, = archives.rglob(f"github-actions-artifact-{proof['artifact']}.zip")
        byte = archive_path.read_bytes()
        if len(byte) != int(proof['bytes']) or sha256(byte).hexdigest() != proof['archive_sha256']:
            raise ValueError(f'the signed dielectric archive changed in shard {shard}')
        with ZipFile(BytesIO(byte)) as archive:
            packed = archive.read(name+'.jsonl.gz')
            receipt = json.loads(archive.read(name+'.jsonl.json'))
        if receipt != dict(sha256=proof['sha256'], lock=proof['lock'], rows=int(proof['rows'])):
            raise ValueError(f'the original receipt changed in shard {shard}')
        rows = [json.loads(line) for line in gzip.decompress(packed).splitlines()]
        if len(rows) != receipt['rows'] or sha256(packed).hexdigest() != receipt['sha256']:
            raise ValueError(f'the original payload changed in shard {shard}')
        yield from ((proof['artifact'], row) for row in rows if row['regime'] in panel.REGIMES)


def has_second_role(roles):
    return any(code[0] == task.INSPECT[1] for code in roles)


def assess(world, plan):
    reference = DeadlineController(panel.reference(world))
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    ordinary = world.pressure_capability().catalogue.ordinary
    policy = learner.CONTROL(reference, world.interface.horizon, plan[1], evidence=True)
    windows = tuple(set(range(base, base+4)) for base in task.REPORT)
    first = second = 0
    for _ in range(RESETS):
        trial, raw, _, valid = authenticated_reset(world, reader, policy, ordinary, world.baseline,
                                                      lambda trace: panel.raw_return(world, trace))
        if not valid or raw < world.baseline:
            raise ValueError('the audit requires protected ordinary outcomes')
        history = set(readings(trial))
        first += not history.isdisjoint(windows[0])
        second += not history.isdisjoint(windows[1])
    return first, second


def audit(item):
    artifact, source = item
    family, law, draw = source['family'], source['regime'], source['draw']
    ledger = source['arms'][study.PRIMARY]
    plan = live_at(ledger['timeline'], source['clocks'][1])
    initial = ledger['receipt']['attempts'][0]['fitted'].get('readout_roles', ())
    released = bool(ledger['scores']['final']['active'])
    active, first, second = (), 0, 0
    if released:
        if not plan:
            raise ValueError('an active policy needs replayable rules')
        if plan[0] == 'recurrent' and plan[1][0][0][0] in study.READOUTS:
            active = plan[1][0][0][2]
        world = panel.Episodes(family, law, 0, f'{NAMESPACE}:{family}:{law}:{draw}')
        try:
            first, second = assess(world, plan)
        finally:
            world.close()
    return dict(artifact=artifact, family=family, law=law, draw=draw, active=released, initial_roles=len(initial),
                initial_late_role=has_second_role(initial), active_roles=len(active),
                active_late_role=has_second_role(active), assessed=RESETS*released, first_report=first,
                second_report=second)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(audit, checked_sources(options.archives), chunksize=4))
    options.output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(options.output, rows)

"""Assemble the registered report with paced, authenticated artifact downloads."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import ZipFile

from wide_transfer import clock_pressure_transfer_shard_recovery as recovery
from wide_transfer.verify_delayed_joint_reply_report import names


DESIGN = recovery.design
REPAIRED_RUN = 49666207298
REPAIR_COMMIT = '3e1316ad2894bc212dab40f3d39101ed74ae829d'
REPAIRS = {('continuous_magnetocaloric_regenerator', 'observation', 2),
           ('continuous_magnetocaloric_regenerator', 'observation', 3),
           ('continuous_magnetocaloric_regenerator', 'observation', 6),
           ('stochastic_antithetic_sample_recovery', 'observation', 5)}
API = f'repos/{recovery.REPO}/actions'


def command(endpoint, *extra):
    return subprocess.run(('gh', 'api', f'{API}/{endpoint}', *extra), capture_output=True, timeout=75)


def fetch(endpoint, *extra):
    for attempt in range(4):
        try:
            result = command(endpoint, *extra)
        except subprocess.TimeoutExpired:
            pass
        else:
            if result.returncode == 0:
                return result.stdout
            message = result.stderr.decode(errors='replace').lower()
            if not any(text in message for text in ('rate limit', 'http 429', 'http 50', 'connection reset')):
                raise ValueError(f'GitHub artifact API failed for {endpoint}')
        if attempt < 3:
            sleep(90 * (attempt + 1))
    raise ValueError(f'GitHub artifact API repeatedly failed for {endpoint}')


def inventory(run, commit, expected):
    metadata = json.loads(fetch(f'runs/{run}'))
    if metadata['head_sha'] != commit or metadata['status'] != 'completed':
        raise ValueError('the source run must be complete at its expected commit')
    fields = '.artifacts[]|select(.expired==false)|[.name,.id,.digest,.size_in_bytes]|@tsv'
    output = fetch(f'runs/{run}/artifacts?per_page=100', '--paginate', '--jq', fields)
    entries = {}
    for line in output.decode().splitlines():
        name, artifact, digest, size = line.split('\t')
        if name.startswith(f'{DESIGN.BASE}-source-'):
            if name in entries:
                raise ValueError(f'repeated artifact name in run {run}')
            entries[name] = int(artifact), digest, int(size)
    if set(entries) != expected:
        raise ValueError(f'the source roster from run {run} differs from the registration')
    return entries


def stage(artifacts, expected, output):
    for index, (name, (number, digest, size)) in enumerate(sorted(artifacts.items()), 1):
        payload = fetch(f'artifacts/{number}/zip')
        if len(payload) != size or 'sha256:' + sha256(payload).hexdigest() != digest:
            raise ValueError(f'archive {number} differs from its signed digest or size')
        members = names(*expected[name])
        with ZipFile(BytesIO(payload)) as archive:
            if sorted(archive.namelist()) != sorted(members):
                raise ValueError(f'archive {number} has an unexpected member roster')
            for member in members:
                (output / member).write_bytes(archive.read(member))
        if index % 30 == 0 or index == len(artifacts):
            print(f'Authenticated {index} of {len(artifacts)} source archives.', flush=True)
        sleep(.85)


def assemble(output):
    recovery.authenticate()
    registered = {(entry['task'], entry['law'], entry['shard']) for entry in DESIGN.matrix()}
    expected = {f'{DESIGN.BASE}-source-{family}-{law}-{shard}': (family, law, shard)
                for family, law, shard in registered}
    repaired = {name for name, identity in expected.items() if identity in REPAIRS}
    original = inventory(recovery.ORIGINAL_RUN, recovery.ORIGINAL_COMMIT, set(expected) - repaired)
    repaired = inventory(REPAIRED_RUN, REPAIR_COMMIT, repaired)
    with TemporaryDirectory() as temporary:
        source = Path(temporary)
        stage(original | repaired, expected, source)
        with DESIGN.study.registration(DESIGN):
            DESIGN.study.harness.assemble(source, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    assemble(parser.parse_args().output)

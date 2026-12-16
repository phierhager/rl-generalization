"""Verify the completed randomized motion study against signed GitHub archives."""

import argparse
from base64 import b64encode
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from zipfile import ZipFile


REPOSITORY = 'phierhager/rl-generalization'
RUN = 49430468819
ASSESSMENT = '27eb2b954b2e19d5048fd95ccd00fb09c390d44e'
REGISTRATION = 'f690eeaf18d378490d0f55ffbc0ea732636004bf6913cc52bd4b27ce1c7329e5'
REPORT_ID = 16829755119
REPORT_SHA256 = '657dde381b4320295e6d4afe84823f58fb9eb88b2986ef63942006eeec721507'
PREFIX = 'randomized-motion-witness'
REPORT = PREFIX + '-report'
ENGINEERING = PREFIX + '-engineering'
REPORT_FILES = {'cells.csv', 'source-receipts.csv', 'verdict.json'}


def request(suffix):
    return subprocess.run(['gh', 'api', f'repos/{REPOSITORY}/{suffix}'], check=True, stdout=subprocess.PIPE).stdout


def digest(value):
    return sha256(value).hexdigest()


def members(archive):
    name, expected, receipt = archive
    response = request(f"actions/artifacts/{receipt['id']}/zip")
    if digest(response) != receipt['digest'].removeprefix('sha256:'):
        raise ValueError(f'GitHub archive digest mismatch for {name}')
    with ZipFile(BytesIO(response)) as group:
        files = {PurePosixPath(item.filename).name: group.read(item)
                 for item in group.infolist() if not item.is_dir()}
        if len(files) != sum(not item.is_dir() for item in group.infolist()) or set(files) != expected:
            raise ValueError(f'unexpected members of signed archive {name}')
    return name, files


def replay(entry):
    from wide_transfer import randomized_motion_witness_study as study

    origin, identity, expected = entry
    reproduced = study.case(identity)
    encoded = (json.dumps(reproduced, sort_keys=True, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if digest(encoded) != expected:
        raise ValueError(f'independent replay differs for {identity}')
    family, law, draw = identity
    return dict(origin=origin, family=family, law=law, draw=draw, sha256=expected)


def source_names(cell):
    stem = f"{cell['task']}-{cell['law']}-{cell['shard']}"
    return {stem + '.jsonl.gz', stem + '.jsonl.json'}


def verify(output):
    from confirmatory.study import write_csv, write_json
    from wide_transfer import randomized_motion_witness_study as study

    run = json.loads(request(f'actions/runs/{RUN}'))
    if run['head_sha'] != ASSESSMENT or run['conclusion'] != 'success' or run['run_attempt'] != 1:
        raise ValueError('the intended first-attempt assessment must have succeeded')
    jobs = json.loads(request(f'actions/runs/{RUN}/jobs?per_page=100'))
    expected_count = len(study.matrix()) + 2
    if jobs['total_count'] != expected_count or len(jobs['jobs']) != expected_count:
        raise ValueError('the registered job roster is incomplete')
    if any(job['status'] != 'completed' or job['conclusion'] != 'success' for job in jobs['jobs']):
        raise ValueError('verify a result only once every registered job succeeded')

    expected = {f"{PREFIX}-source-{cell['task']}-{cell['law']}-{cell['shard']}": source_names(cell)
                for cell in study.matrix()}
    expected[ENGINEERING] = set().union(*(source_names(cell) for cell in study.matrix(1)))
    expected[REPORT] = REPORT_FILES
    response = json.loads(request(f'actions/runs/{RUN}/artifacts?per_page=100'))
    receipts = {item['name']: item for item in response['artifacts']}
    if response['total_count'] != len(expected) or set(receipts) != set(expected):
        raise ValueError('the signed archive roster must include every source, engineering and report archive')
    report = receipts[REPORT]
    if report['id'] != REPORT_ID or report['digest'] != f'sha256:{REPORT_SHA256}':
        raise ValueError('the selected signed report changed')
    for item in receipts.values():
        provenance = item['workflow_run']
        if item['expired'] or provenance['id'] != RUN or provenance['head_sha'] != ASSESSMENT:
            raise ValueError('a source archive belongs to the wrong assessment')

    science, engineering, reference, assembled = (output / name for name in ('science', 'engineering', 'report', 'rebuilt'))
    directories = {ENGINEERING: engineering, REPORT: reference}
    requests = [(name, members_expected, receipts[name]) for name, members_expected in sorted(expected.items())]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for name, files in pool.map(members, requests):
            destination = directories.get(name, science)
            destination.mkdir(parents=True, exist_ok=True)
            for file, payload in files.items():
                (destination / file).write_bytes(payload)

    with study.registration():
        if study.harness.seal() != REGISTRATION:
            raise ValueError('working tree does not reproduce the frozen scientific lock')
        study.harness.assemble(science, assembled)
    for file in sorted(REPORT_FILES):
        if (assembled / file).read_bytes() != (reference / file).read_bytes():
            raise ValueError(f'independent archive assembly changed {file}')

    sample, science_count, losses = [], 0, 0
    for directory in (science, engineering):
        for path in sorted(directory.glob('*.jsonl.gz')):
            with gzip.open(path, 'rb') as records:
                for encoded in records:
                    row = json.loads(encoded)
                    if directory == science:
                        science_count += 1
                    loss = any(item.get('losses', 0) > 0 for item in row['arms'].values())
                    losses += directory == science and loss
                    if directory == engineering or loss or row['draw'] in (study.DRAWS[0], study.DRAWS[-1]):
                        identity = row['family'], row['law'], row['draw']
                        sample.append((directory.name, identity, digest(encoded)))
    if science_count != len(study.matrix(1)) * len(study.DRAWS):
        raise ValueError('the assembled assessment must account for every registered draw')
    with ProcessPoolExecutor(max_workers=4) as workers:
        replayed = list(workers.map(replay, sample))
    write_csv(assembled / 'independent-replays.csv', replayed)
    write_csv(assembled / 'signed-sources.csv', [
        dict(name=name, artifact=receipt['id'], sha256=receipt['digest'].removeprefix('sha256:'),
             bytes=receipt['size_in_bytes'])
        for name, receipt in sorted(receipts.items())
    ])
    write_json(assembled / 'verification.json', dict(
        run=RUN, assessment_commit=ASSESSMENT, registration_sha256=REGISTRATION,
        report_artifact=REPORT_ID, report_sha256=REPORT_SHA256, jobs=expected_count,
        science_archives=len(study.matrix()), science_draws=science_count,
        engineering_replays=sum(row['origin'] == 'engineering' for row in replayed),
        science_replays=sum(row['origin'] == 'science' for row in replayed), operating_loss_draws=losses,
        byte_identical_report_files=sorted(REPORT_FILES),
    ))
    for file in sorted(assembled.iterdir()):
        data = file.read_bytes()
        encoded = b64encode(data).decode()
        parts = [encoded[index:index + 6000] for index in range(0, len(encoded), 6000)]
        for number, part in enumerate(parts):
            print(f'MOTION_RESULT|{file.name}|{digest(data)}|{number}|{len(parts)}|{part}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout.resolve()))
    verify(args.output)

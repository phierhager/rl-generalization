"""Download and verify the original shards without bursting the GitHub API."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
import os
from pathlib import Path
from time import sleep, time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

from wide_transfer import live_local_scope_transfer_external as design
from wide_transfer.verify_delayed_joint_reply_report import names


ORIGIN = 'https://api.github.com/repos/phierhager/rl-generalization/actions'
SOURCE_RUN = 49984698028


def wait_for_retry(error, attempt):
    retry_after = error.headers.get('Retry-After')
    if retry_after and retry_after.isdigit():
        return max(1, int(retry_after))
    if error.headers.get('X-RateLimit-Remaining') == '0':
        reset = error.headers.get('X-RateLimit-Reset', '')
        if reset.isdigit():
            return max(1, int(reset) - int(time()) + 1)
    if error.code == 403 and b'secondary rate limit' in error.read(8192):
        return 60 * (attempt + 1)
    if error.code in (429, 500, 502, 503, 504):
        return 2 ** attempt
    return None


def get(path, token):
    for attempt in range(6):
        request = Request(ORIGIN + path, headers={'Accept': 'application/vnd.github+json',
                                                 'User-Agent': 'registered-research-report'})
        request.add_unredirected_header('Authorization', f'Bearer {token}')
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except HTTPError as error:
            delay = wait_for_retry(error, attempt)
            if delay is None or attempt == 5:
                raise RuntimeError(f'GitHub source request failed with HTTP {error.code} for {path}') from None
            sleep(delay)
        except (TimeoutError, URLError):
            if attempt == 5:
                raise RuntimeError(f'GitHub source request failed after retries for {path}') from None
            sleep(2 ** attempt)


def recover(output):
    token = os.environ['GH_TOKEN']
    root = f'/runs/{SOURCE_RUN}/artifacts?per_page=100'
    first = json.loads(get(root + '&page=1', token))
    expected = {f"{design.BASE}-source-{job['task']}-{job['law']}-{job['shard']}": job
                for job in design.matrix()}
    artifacts = first['artifacts']
    for page in range(2, ceil(first['total_count'] / 100) + 1):
        artifacts.extend(json.loads(get(f'{root}&page={page}', token))['artifacts'])
    scientific = [entry for entry in artifacts if entry['name'] in expected]
    if len(scientific) != len(expected) or {entry['name'] for entry in scientific} != set(expected):
        raise ValueError('the source run must contain one archive per registered scientific shard')

    output.mkdir(parents=True, exist_ok=True)
    for i, entry in enumerate(sorted(scientific, key=lambda item: item['name'])):
        if i:
            sleep(.5)
        artifact = int(entry['id'])
        if entry['expired']:
            raise ValueError(f'the original artifact {artifact} expired')
        data = get(f'/artifacts/{artifact}/zip', token)
        if len(data) != entry['size_in_bytes'] or entry['digest'] != 'sha256:' + sha256(data).hexdigest():
            raise ValueError(f'GitHub archive {artifact} failed verification')
        job = expected[entry['name']]
        members = names(job['task'], job['law'], job['shard'])
        with ZipFile(BytesIO(data)) as archive:
            if sorted(archive.namelist()) != sorted(members):
                raise ValueError(f'GitHub archive {artifact} has an unexpected file roster')
            for member in members:
                (output / member).write_bytes(archive.read(member))
    print(f'Authenticated {len(scientific)} archives from registered run {SOURCE_RUN}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    recover(parser.parse_args().output)

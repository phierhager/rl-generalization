"""Exercise both arms and their exact ledgers on previously disclosed mechanisms."""

from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json

from wide_transfer import lease_retention_panel as disclosed
from wide_transfer.recurrent_option_evaluation import ARMS, Evaluation
from wide_transfer.recurrent_option_study import ENGINEERING, validate


PANEL = Evaluation('sealed-recurrent-engineering-fixture', disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                   disclosed.reference, disclosed.witness, disclosed.enforced_floor, disclosed.raw_return, disclosed.ceiling)


def fixture(identity):
    row = PANEL.case(*identity)
    validate(PANEL, row, identity)
    payload = json.dumps(row, sort_keys=True)
    validate(PANEL, json.loads(payload), identity)
    primary = row['arms'][ARMS[-1]]
    releases = 0 if primary['refused'] else len(primary['receipt']['service'])
    return *identity, releases, sha256(payload.encode()).hexdigest()


if __name__ == '__main__':
    known = [(family, law, ENGINEERING) for family in disclosed.FAMILIES for law in disclosed.regimes(family)]
    disclosed.lock()
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(fixture, known))
    if len(results) != 23 or not any(result[3] > 1 for result in results):
        raise ValueError('disclosed engineering must exercise active service and renewal')
    for result in results:
        print(*result)

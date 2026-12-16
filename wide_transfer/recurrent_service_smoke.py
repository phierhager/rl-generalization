"""Exercise all service roles on the previously disclosed recurrent option fixtures."""

from hashlib import sha256
import json

from wide_transfer import recurrent_option_panel as disclosed
from wide_transfer.recurrent_service_evaluation import ARMS, Evaluation, verdict
from wide_transfer.recurrent_service_study import validate


def main():
    prior = disclosed.PANEL
    panel = Evaluation(prior.namespace, disclosed.FAMILIES, disclosed.regimes, disclosed.Episodes,
                       disclosed.reference, disclosed.witness, disclosed.enforced_floor, disclosed.raw_return,
                       disclosed.ceiling)
    cells = []
    for family in disclosed.FAMILIES:
        for law in disclosed.regimes(family):
            identity = family, law, disclosed.ENGINEERING
            result = panel.case(*identity)
            encoded = json.dumps(result, sort_keys=True, separators=(',', ':'))
            record = json.loads(encoded)
            validate(panel, record, identity)
            if disclosed.FAMILIES[family].qualified:
                fixed = dict(record['arms'][ARMS[0]]['receipt'])
                expected = prior.case(*identity)['arms'][ARMS[0]]['receipt']
                for extra in ('service_modes', 'operation', 'ordinary_mode'):
                    fixed.pop(extra)
                if fixed != json.loads(json.dumps(expected)):
                    raise ValueError('the fixed arm must reproduce the earlier chronological record')
            cells.extend(panel.aggregate(family, law, [record]))
            print(family, law, sha256(encoded.encode()).hexdigest(), flush=True)
    summary = verdict(cells)
    encoded = json.dumps(dict(cells=cells, verdict=summary), sort_keys=True, separators=(',', ':'))
    print('report', sha256(encoded.encode()).hexdigest())


if __name__ == '__main__':
    main()

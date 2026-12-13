"""Check which late sampling observations the reverified released policy can retain."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import observed_effect_external_panel as design
from wide_transfer import observed_effect_external_study as study
from wide_transfer import observed_effect_external_tasks as tasks
from wide_transfer import persistent_event_feedback as event
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES


def inspect(item):
    family, law, draw = item['family'], item['law'], int(item['draw'])
    row = study.evaluate((family, law, draw), design.__name__)
    payload = (json.dumps(row, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    if sha256(payload).hexdigest() != item['sha256']:
        raise ValueError('the readout audit requires the exact previously authenticated source row')
    ledger = row['arms'][study.portfolio.PRIMARY]
    ticket = live_at(ledger['timeline'], row['clocks'][-1])
    rules = ticket[1] if ticket else ()
    metadata = rules[0][0] if rules else ()
    groups, continuation = metadata[1:] if metadata and metadata[0] == event.TAG else ((), None)
    reports = {tasks.REPORT_A, tasks.REPORT_A+1, tasks.REPORT_B, tasks.REPORT_B+1}
    attempts = ledger['receipt']['attempts']
    learned_roles = sum(len(attempt['fitted'].get('readout_roles', ())) for attempt in attempts)
    checked = sum(attempt['fitted'].get('readout_validated', False) for attempt in attempts)
    remembered = set(token for group in groups for token in group)
    return dict(family=family, law=law, draw=draw, sha256=item['sha256'], active=bool(ticket),
                tag=metadata[0] if metadata else '', retained_tokens=tuple(sorted(remembered)),
                retained_report_tokens=len(remembered&reports), continuation=bool(continuation),
                learned_roles=learned_roles, checked_readout_attempts=checked)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replays', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    with args.replays.open(newline='', encoding='utf-8') as source:
        cases = [row for row in DictReader(source) if row['family'] == design.MEMORY_FAMILY and row['law'] in REGIMES]
    if len(cases)!=15:
        raise ValueError('the audit needs each of the preselected ordinary late sampling replays')
    with ProcessPoolExecutor(max_workers=3) as pool:
        write_csv(args.output, list(pool.map(inspect,cases)))

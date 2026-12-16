"""Replay verified source cases and record which repair condition failed."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import partial_transport_panel as design, partial_transport_live as live
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.partial_transport_live import PROBES
from wide_transfer.public_response_policy import RecordedResponse, KEY
from wide_transfer.study import ticket_at


def audit(family, root, output):
    replay = {}
    for stage in ('engineering', 'qualification'):
        path = root / stage / f'{family}-0.jsonl.gz'
        _, rows = verified_shard(path, design.lock())
        for row in rows:
            if row['draw'] in (design.ENGINEERING, design.DRAWS.start):
                replay[row['draw'], row['regime']] = row
    if len(replay) != 2 * len(design.regimes(family)):
        raise ValueError(f"missing original engineering or first-qualification draw for {family}")
    normal = live.repair
    observations = []
    for (draw, law), row in sorted(replay.items()):
        traces = []

        def observe(world, learned, reference, seed, end, effort, attempt, incumbent, *, use_partial):
            cap = world.interface.horizon + 1
            allowance = min(4096, (end - world.spent) // 2)
            traces.append((world.spent, type(incumbent.base).__name__, isinstance(incumbent.base, RecordedResponse),
                           allowance >= PROBES + max(768, 9 * cap)))
            return normal(world, learned, reference, seed, end, effort, attempt, incumbent, use_partial=use_partial)

        seed = f'{design.NAMESPACE}:{family}:{draw}'
        with patch.object(live, 'repair', observe):
            learned, mixed = design.PANEL.learn_arm(family, law, seed, row['switch'], 'partial_response')
        original = row['arms']['partial_response']
        if learned['initial'] != original['initial'] or learned['paid'] != original['paid'] or mixed != original['mixed']:
            raise ValueError(f"the replay changed the original outcome of {family}/{law}/{draw}")
        for check, time in row['clocks'].items():
            if ticket_at(learned['tickets'], time) != original['assessment'][check]['policy']:
                raise ValueError(f"the replay changed the {check} policy of {family}/{law}/{draw}")
        calls = [item for item in traces if row['switch'] <= item[0] <= row['clocks']['final']]
        initial = learned['records'].get(learned['initial'], {}).get('deadline', {})
        observations.append(dict(family=family, regime=law, draw=draw,
                                 initial_choice=learned['cycles'][0]['selected'] if learned['cycles'] else '',
                                 initial_response=KEY in initial, initial_approved=learned['initial'] is not None,
                                 any_post_edit_alarm=any(row['switch'] <= a['time'] <= row['clocks']['final'] for a in learned['alarms']),
                                 repair_calls=len(calls), repair_types='|'.join(c[1] for c in calls),
                                 response_input=sum(c[2] for c in calls), adequate_budget=sum(c[3] for c in calls),
                                 allowed_response_check=sum(c[2] and c[3] for c in calls),
                                 progress_repairs=sum(c['released'] for c in learned.get('progress_repairs', ()))))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, observations)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', required=True)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    audit(**vars(args))

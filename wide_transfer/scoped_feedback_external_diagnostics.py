"""Reproduce signed compact qualifications and expose the learner's fit stages."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from csv import DictReader
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import readout_response_window_study as window
from wide_transfer import scoped_feedback_external_panel as registration
from wide_transfer import scoped_feedback_portfolio as portfolio


def stage(family, law, draw, arm, index, attempt, floor, switch):
    fit, audit = attempt['fitted'], attempt['audit']
    transitions = fit.get('transition_fit', {})
    coherent = fit.get('coherent_fit', {})
    scout = fit.get('feedback_scout', ())
    transition_returns = transitions.get('receipts', ())
    return dict(
        family=family, law=law, draw=draw, arm=arm, attempt=index,
        branch=fit.get('feedback_branch') if arm==portfolio.PRIMARY else 'transition_control',
        start_relative=attempt['start']-switch, fit_charge=audit['start']-attempt['start'],
        scout_resets=len(scout), positive_scout=sum(raw>floor and valid for raw,_,valid,_,_ in scout),
        coherent_draws=coherent.get('fit_resets', 0), coherent_positive=coherent.get('positive', 0),
        coherent_bank=coherent.get('routed', 0), coherent_archive=fit.get('coherent_repair', {}).get('selected') is not None,
        transition_draws=len(transition_returns),
        transition_positive=sum(raw>floor and valid for raw,_,valid in transition_returns),
        transition_states=transitions.get('states'), transition_status=transitions.get('status'),
        transition_transport=fit.get('transition_repair', {}).get('chosen') is not None,
        passed_audit=attempt['approved'], proposed=attempt['rules'] is not None, audit_status=audit['status'],
        failed_raw_scope=portfolio.fit_failure(attempt, floor),
    )


def summarize(sample):
    family, law, draw = sample['family'], sample['law'], int(sample['draw'])
    if not registration.FAMILIES[family].qualified:
        return []
    original = window.Evaluation.case
    stages = []

    def record(evaluator, *identity):
        full = original(evaluator, *identity)
        floor, switch = full['baseline']['value'], full['switch']
        for arm, result in full['arms'].items():
            stages.extend(stage(family, law, draw, arm, index, attempt, floor, switch)
                          for index, attempt in enumerate(result['receipt']['attempts']))
        return full

    with patch.object(window.Evaluation, 'case', record):
        compact = registration.PANEL.case(family, law, draw)
    wire = (json.dumps(compact, sort_keys=True, allow_nan=False, separators=(',', ':'))+'\n').encode()
    if sha256(wire).hexdigest() != sample['sha256']:
        raise ValueError(f'stages do not reproduce the signed history for {family}/{law}/{draw}')
    return stages


def parity_ceiling():
    """Best possible matched commit count if the only memory is each token's revisit parity."""
    by_first_channel = {}
    for channels in product(range(2), repeat=7):
        for clue in range(3):
            count, targets = Counter(), {}
            phases = [clue, (clue+1)%3]
            for channel in channels:
                parity = count[channel]%2
                count[channel] += 1
                phases[channel] = (phases[channel]+1)%3
                targets.setdefault((channel, parity), Counter())[phases[channel]] += 1
            maximum = sum(max(actions.values()) for actions in targets.values())
            by_first_channel[count[0]] = max(by_first_channel.get(count[0], 0), maximum)
    return sorted(by_first_channel.items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('replays',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    with args.replays.open(newline='') as handle:
        samples = list(DictReader(handle))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for result in pool.map(summarize, samples) for row in result])
    print('Interlock parity ceiling by number of commits on channel 0:', parity_ceiling())

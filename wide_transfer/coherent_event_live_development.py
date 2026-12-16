"""Measure live admission and repair of coherent event feedback on disclosed tasks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace

from confirmatory.study import write_csv
from wide_transfer import checked_coherent_event_service as coherent
from wide_transfer import event_feedback_composition_development as fixed
from wide_transfer.envelope_panel import Family


NAMESPACE = 'disclosed-live-coherent-event-composition'
LAWS = 'stationary', 'dynamics', 'objective', 'observation', 'actions', 'aliased', 'misdirected'


def compare(identity):
    family, law, draw = identity
    if family == fixed.ALLOCATION:
        design = fixed.external
    else:
        variants = fixed.event.JITTERED
        families = {name: Family(task.horizon, task.baseline, True) for name, task in variants.items()}
        design = SimpleNamespace(**vars(fixed.event.panel(True)), FAMILIES=families, REFUSAL='unprotected')
    results = []
    for arm in ('checked_event_replay', 'coherent_feedback'):
        if arm == 'checked_event_replay':
            row = coherent.prior.evaluate(design, identity, NAMESPACE, use_signal=True)
        else:
            row = coherent.evaluate(design, identity, NAMESPACE)
        outcome, = row['arms'].values()
        repairs = [trial for trial in outcome['trials']
                   if trial['approval'] and row['switch'] <= trial['start'] and trial['finish'] <= row['clocks']['final']]
        results.append(dict(family=family, law=law, draw=draw, arm=arm, initial=outcome['initial'] is not None,
                            all_releases=sum(trial['approval'] for trial in outcome['trials']), repairs=len(repairs),
                            coherent_releases=sum(trial['approval'] and trial['route'] == coherent.TAG
                                                  for trial in outcome['trials']),
                            repair_delay=repairs[0]['finish'] - row['switch'] if repairs else None,
                            final_active=outcome['scores']['final']['active'], cumulative=outcome['cumulative_gain'],
                            raw_loss=outcome['any_raw_loss'] or any(score['raw_loss'] for score in outcome['scores'].values()),
                            paid_loss=outcome['paid_loss'], scope=outcome['scope_failure'],
                            **{name: score['gain'] for name, score in outcome['scores'].items()}))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first-draw', type=int, required=True)
    parser.add_argument('--draws', type=int, default=8)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = product((fixed.ALLOCATION, fixed.INVESTMENT), LAWS, range(args.first_draw, args.first_draw + args.draws))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(args.output, [row for batch in pool.map(compare, cases) for row in batch])

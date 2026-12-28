"""Replay the disclosed engineering histories for ordered program repair."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path

from confirmatory.study import write_csv, write_json
from wide_transfer import live_inferred_complete_programs_external as panel
from wide_transfer import live_ordered_policy_credit as service
from wide_transfer.verified_native_routing_support import signature


ENGINEERING, NAMESPACE = 2342598, 'ordered-program-live-engineering'
CASES = [(family, law, ENGINEERING) for family, edit in panel.NOMINATIONS.items()
         for law in ('stationary', edit, 'aliased', 'misdirected')]
CASES.extend((panel.REFUSAL, law, ENGINEERING) for law in ('unspecified', 'misdeclared'))


def evaluate(identity, namespace=NAMESPACE, panel_name=panel.__name__):
    design = import_module(panel_name)
    common, records = None, {}
    for arm in service.ARMS:
        header, trace = service.collect(design, identity, arm, namespace)
        if common is not None and common != header:
            raise ValueError('the intervention must preserve the edit and assessment clocks')
        common = header
        records[arm] = trace
    return dict(common, arms=records)


def report(assay):
    for row in assay:
        for arm, trace in row['arms'].items():
            identity = dict(arm=arm, family=row['family'], law=row['law'], draw=row['draw'],
                            refused=trace.get('refused'), spent=trace['spent'], receipt=signature(trace))
            if trace.get('refused'):
                yield identity
                continue
            admitted = [trial for trial in trace['trials'] if trial['approval']]
            events = {event['start']: event for event in trace['binding_events'] if 'ordered_program' in event}
            ordered = [trial for trial in admitted if events.get(trial['start'], {}).get('ordered_nomination')]
            fresh = [trial for trial in ordered if trial['start'] >= row['switch']]
            if any(not trial['repair_challenges'] for trial in fresh):
                raise ValueError('fresh ordered decisions must pass independent repair pressure')
            final_active = trace['scores']['final']['active']
            final = max((trial for trial in admitted if trial['finish'] <= row['clocks']['final']),
                        key=lambda trial: trial['finish']) if final_active else None
            yield dict(identity, **{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                       approved=len(admitted), ordered=len(ordered), ordered_fresh=len(fresh),
                       archive=sum(events[trial['start']]['ordered_program']['status'] == 'ordered_archive' for trial in ordered),
                       ordered_recognized=sum(bool(event['ordered_readback']) for event in events.values()),
                       ordered_final=final in ordered, final_active=final_active, raw=bool(trace['raw_loss']),
                       paid=bool(trace['paid_loss']), scope=bool(trace['scope_failure']), alarm_count=len(trace['alarms']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=3)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        assessment = list(pool.map(evaluate, CASES))
    write_csv(args.output, list(report(assessment)))
    write_json(args.output.with_suffix('.json'), assessment)

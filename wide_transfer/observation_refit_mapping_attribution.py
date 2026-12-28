"""Locate synthesis and screening failures by replaying signed pure recoding histories."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer.observation_refit_external_path_support import selected_sources
from wide_transfer import observation_refit_transfer_external as design


def replay(line):
    row = json.loads(line)
    identity = row['family'], row['law'], row['draw']
    family, law, draw = identity
    forward = design.TASKS[family].permutation
    inverse = {new: old for old, new in forward.items()}
    outputs = []
    for arm in (design.study.PROFILE, design.study.PAYOFF):
        service = design.study.development.live
        learner = service.development
        banks = []
        start = None
        propose, rank = learner.profile_assignments, learner.rank
        attempt = service.Attempt.propose

        def record_start(method, trials, reference, commands, seed):
            nonlocal start
            start = trials.world.spent
            return attempt(method, trials, reference, commands, seed)

        def capture(source, target):
            bank = propose(source, target)
            banks.append(dict(start=start, source=set(source), target=set(target), bank=[mapping for _, mapping in bank],
                              selected=bank[0][1] if bank else {}))
            return bank

        def capture_rank(bank, *args):
            result = rank(bank, *args)
            banks[-1]['selected'] = result[0][2]
            return result

        with (patch.multiple(learner, profile_assignments=capture, rank=capture_rank),
              patch.object(service.Attempt, 'propose', record_start)):
            header, trace = design.study.collect(design, identity, arm, design.study.NAMESPACE)
        signed_header = {key: value for key, value in row.items() if key != 'arms'}
        if json.loads(json.dumps(header)) != signed_header or json.loads(json.dumps(trace)) != row['arms'][arm]:
            raise ValueError('mapping instrumentation must reproduce the signed scientific service history')
        registered = {event['start']:event for event in trace['binding_events'] if 'bank' in event}
        for detail in banks:
            start = detail['start']
            event = registered.get(start, {})
            if event and len(detail['bank']) != event['bank']:
                raise ValueError('attribute the same number of mappings considered in the signed trace')
            if start < row['switch']:
                continue
            old = detail['source']
            current = detail['target']
            # After a successful fresh fit the archive can already use the edited alphabet.
            same = bool(old) and old <= set(inverse)
            pairs = ((word,word) for word in current) if same else inverse.items()
            truth = {word: prior for word, prior in pairs if word in current and prior in old}
            correct = lambda mapping: sum(truth.get(word) == label for word, label in mapping.items())
            bank = detail['bank']
            selected = detail['selected']
            values = dict(event['measured'])
            outputs.append(dict(family=family,law=law,draw=draw,arm=arm,start=start,
                                signed_sha256=sha256(line).hexdigest(), old_vocabulary=len(old), new_vocabulary=len(current),
                                same_readout=same, bank=len(bank), mapped=len(selected), true_on_scoped_keys=len(truth),
                                most_correct=max((correct(mapping) for mapping in bank),default=0), selected_correct=correct(selected),
                                full_map_available=any(mapping==truth for mapping in bank) and len(truth)==len(forward),
                                approved_screen=event.get('accepted', False), nominated=event.get('mode'),
                                fresh_screen=values.get('fresh'), complete_screen=values.get('complete')))
    return outputs


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output,[row for group in pool.map(replay,selected_sources(args.verified_report, 2)) for row in group])

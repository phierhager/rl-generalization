"""Separate reward access and structure identification in signed external replays."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import verify_delayed_joint_reply_report as check
from wide_transfer.verify_randomized_motion_transfer_replays import compare

design=check.design
portfolio=check.study.portfolio
BASE_STEP=design.Episodes.step
BASE_EXAMINE=portfolio.delayed.examine
BASE_NOMINATE=portfolio.delayed.nominate
BASE_REPLIES=portfolio.replies.discover
BASE_MEASURE=portfolio.replies.MEASURE


def diagnose(line):
    registered=json.loads(line)
    family,law,draw=(registered[key] for key in ('family','law','draw'))
    counts=Counter()
    results=Counter()
    best=0.
    anchors=[]

    def step(world,command):
        nonlocal best
        start=world.start if world.start is not None else world.spent
        action,outcome=BASE_STEP(world,command)
        if (outcome.done and world.discovery_scope and world.requested==world.menu.ordinary
                and world.pressure_mode_verified(world.requested)):
            counts['neutral_completed']+=1
            phase='pre_edit' if world.spent<=world.switch else ('post_edit' if start>=world.switch else 'spans_edit')
            counts[f'{phase}_completed']+=1
            above=world.raw-world.baseline
            counts['neutral_positive']+=above>1.e-12
            counts[f'{phase}_positive']+=above>1.e-12
            best=max(best,above)
        return action,outcome

    def examine(*args):
        result=BASE_EXAMINE(*args)
        counts['clock_preview']+=1
        counts['clock_found']+=result is not None
        return result

    def nominate(*args):
        rules,proof=BASE_NOMINATE(*args)
        counts['numeric_surveys']+=1
        results[f"numeric-{proof['status']}"]+=1
        counts['numeric_proposals']+=bool(rules)
        return rules,proof

    def discover(*args,**kwargs):
        result=BASE_REPLIES(*args,**kwargs)
        counts['symbolic_surveys']+=1
        results[f"symbolic-{result[3]['status']}"]+=1
        counts['symbolic_proposals']+=result[2] is not None
        return result

    def measure(records):
        observed=BASE_MEASURE(records)
        if observed is not None:
            words=observed[0]
            visits=np.flatnonzero(np.all(words==words[:,:1],axis=0)).tolist()
            anchors.append(dict(length=words.shape[1],visits=visits))
        return observed

    with (patch.object(design.Episodes,'step',step),patch.multiple(portfolio.delayed,examine=examine,nominate=nominate),
          patch.multiple(portfolio.replies,discover=discover,MEASURE=measure)):
        played=portfolio.case(design,(family,law,draw),delayed_motion=True,joint_replies=True,
                              namespace=check.study.NAMESPACE)
    target=registered['arms'][portfolio.PRIMARY]
    primary=played['arms'][portfolio.live.PRIMARY]
    compare(json.loads(json.dumps(primary,allow_nan=False)),target)
    return dict(family=family,law=law,draw=draw,sha256=sha256(line).hexdigest(),
                best_neutral_gain=best/(design.ceiling(family,law)-design.FAMILIES[family].baseline),
                final_gain=primary.get('scores',{}).get('final',{}).get('gain'),
                detail=json.dumps(dict(results),sort_keys=True),
                anchors=json.dumps(anchors,sort_keys=True),
                **{label:counts[label] for label in ('neutral_completed','neutral_positive','clock_preview','clock_found',
                                                     'numeric_surveys','numeric_proposals','symbolic_surveys','symbolic_proposals',
                                                     'pre_edit_completed','pre_edit_positive','post_edit_completed',
                                                     'post_edit_positive','spans_edit_completed','spans_edit_positive')})


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('sources', type=Path)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=6)
    args = cli.parse_args()
    metadata = json.loads(args.sources.read_text())
    items=design.matrix(1)
    member_names=[name for row in items for name in check.names(row['task'],row['law'],0)]
    arc=check.authenticated_members(metadata[f'{design.BASE}-engineering'],member_names)
    lock=design.lock()
    jobs=[check.signed_rows(arc,row['task'],row['law'],0,lock,engineering=True)[1][0] for row in items]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records=list(pool.map(diagnose,jobs))
    write_csv(args.output, records)
    for row in records:
        print(row['family'],row['law'],*(row[k] for k in ('neutral_completed','neutral_positive','best_neutral_gain',
              'clock_preview','clock_found','numeric_proposals','symbolic_proposals','final_gain')))

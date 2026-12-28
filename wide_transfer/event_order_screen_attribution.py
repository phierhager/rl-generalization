"""Replay the screened ordered candidates on the original independent assessments."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import read_csv, read_json, write_csv
from wide_transfer import protected_event_order_queries as study
from wide_transfer import protected_event_order_query_report as report
from wide_transfer.panel import REGIMES


def roster(directory):
    verified = read_json(directory/'verification.json')
    if verified['registration'] != report.lock() or verified['exact_replays'] != len(study.DRAWS)+1:
        raise ValueError('require the independently reproduced development cohort')
    family = study.design.catalogue()[0].MOTIF
    for row in read_csv(directory/'report'/'arms.csv'):
        if row['family'] == family and row['law'] in REGIMES and row['arm'] == study.ADAPTIVE:
            yield row


def replay(row):
    family, law, draw, arm = (row[key] for key in ('family','law','draw','arm'))
    seed = f'{study.NAMESPACE}:{family}:{draw}'
    floor = study.design.FAMILIES[family].baseline
    width = study.design.ceiling(family, law) - floor
    (initial, later, commands, reference, horizon, versions, queries), charge = study.collect(family, law, seed, arm)
    if (row['initial_sha256'] != study.original.encoding(initial)
            or row['followup_sha256'] != study.original.encoding(later)
            or row['queries_sha256'] != study.original.encoding(queries)
            or int(row['fit_charge']) != charge):
        raise ValueError('require the original protected query record')
    candidates, _ = study.original.propose(initial + later, commands, reference, horizon, floor, seed)
    binding = versions.selection() if versions is not None else None
    if binding is not None:
        candidates = {name: actor for name, actor in candidates.items() if not name.startswith('group_')}
        candidates['group_ordered'] = study.live.live.DeadlineController(study.event.OrderedPolicy(versions.structure, binding, reference))
    selected, accepted, measured, _, _ = study.original.screen(study.design, family, law, seed, study.original.GROUPED, candidates, floor)
    if (selected, str(accepted)) != (row['selected'], row['accepted']):
        raise ValueError('reproduce the original short screen before comparing candidates')

    def assess(actor):
        def gather(trials, _capability):
            return tuple(score for _, score in trials.gather(actor,study.original.ASSESS,'held_out_query_assessment'))
        returns, _ = study.protected(study.design, family, law, f'{seed}:assessment', study.original.ASSESS, gather)
        return returns

    if accepted:
        chosen = assess(candidates[selected])
    else:
        chosen = assess(study.live.live.DeadlineController(reference))
    if study.original.encoding(chosen) != row['assessment_sha256']:
        raise ValueError('reproduce the independently scored release')
    qualities, losses = {}, {}
    for name, actor in candidates.items():
        returns = chosen if accepted and name==selected else assess(actor)
        qualities[name] = (mean(returns) - floor) / width
        losses[name] = sum(raw < floor for raw in returns)
    best = max((name for name,loss in losses.items() if loss==0), key=qualities.__getitem__, default=None)
    return dict(family=family, law=law, draw=int(draw), choice=selected, accepted=accepted,
                selected_gain=float(row['gain']), hindsight_gain=max(0.,qualities[best]) if best is not None else 0.,
                hindsight_candidate=best, supported_order=binding is not None,
                unique_order=bool(versions and len(versions.surviving)==1 and versions.positive),
                **{name+'_gain':value for name,value in qualities.items()},
                **{name+'_screen':(value-floor)/width for name,value in measured.items()},
                **{name+'_raw_losses':value for name,value in losses.items()})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--workers', type=int, default=7)
    args = cli.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, list(pool.map(replay, roster(args.verified_report))))

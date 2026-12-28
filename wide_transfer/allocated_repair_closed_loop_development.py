"""Replay disclosed recovery cycles with adaptive audit and wider cue screening."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import groupby, product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import feedback_composition_panel, feedback_role_panel
from wide_transfer.allocated_feedback_study import verify_screen
from wide_transfer.allocated_repair import ARMS, run
from wide_transfer.allocated_repair_qualification import verify_audit
from wide_transfer.feedback_role_evaluation import Evaluation
from wide_transfer.fixed_disagreement_audit import AuditEpisode
from wide_transfer.gain_allocation import ARMS as ALLOCATIONS
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.protected_prefix_evidence import certificate
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.triggered_audit_transfer import PHASES


LAWS = ('dynamics', 'misdirected')
PANELS = {'cue_role': feedback_role_panel, 'composition': feedback_composition_panel}


def replay(design, identity, seed, switch, arm):
    family, law, _ = identity
    world = design.Episodes(family, law, switch, f'allocated-repair-training:{seed}')
    allocation = ALLOCATIONS[0] if arm == ARMS[0] else ALLOCATIONS[2]
    try:
        outcome = run(world, design.reference(world), seed, world.baseline,
                      lambda trial: design.raw_return(world, trial), arm, 'common_rate')
        verify_audit(outcome, world.interface.horizon + 1, f'repair:{seed}', world.baseline, allocation,
                     reject_unsafe=arm != ARMS[0])
        repair = outcome['repair']
        if repair is not None:
            verify_screen(design.PANEL, outcome, identity, seed, arm, live_at(outcome['timeline'], repair['finish']))
        if arm == ARMS[0] and repair is not None and repair['audit_log'] is not None:
            samples = [AuditEpisode(*row[:-2]) for row in repair['audit_log']['episodes']]
            sealed = certificate(samples, world.baseline, AUDIT_TAIL)
            if any(repair['proof'][name] != value for name, value in sealed.items()):
                raise ValueError('balanced assignment changed the sealed certificate on the same samples')
        return outcome
    finally:
        world.close()


def compare(identity, panel):
    design = PANELS[panel]
    family, law, draw = identity
    seed = f'allocated-repair:{family}:{draw}'
    switch, clocks = schedule(seed)
    settings = design.FAMILIES[family]
    floor, width = settings.baseline, design.ceiling(family, law) - settings.baseline
    assessment = Evaluation(design.NAMESPACE, design.FAMILIES, design.regimes, design.Episodes, design.reference,
                            design.witness, design.enforced_floor, design.raw_return, design.ceiling)
    results, assessed = [], {}
    for arm in ARMS:
        outcome = replay(design, identity, seed, switch, arm)
        repaired, budget = outcome['repair'], outcome['budget']
        if arm == ARMS[0]:
            control = outcome
        elif (outcome['initial_proof'] != control['initial_proof'] or outcome['alarms'][:1] != control['alarms'][:1]
              or repaired and repaired['parent'] != control['repair']['parent']):
            raise ValueError('the development arms must share exploration and the first repair predecessor')
        for phase, clock in zip(PHASES, clocks, strict=True):
            active = live_at(outcome['timeline'], clock)
            if active is not None and active not in assessed:
                assessed[active] = assessment.assess_guarded(family, law, seed, active)
            score = assessed.get(active)
            results.append(dict(family=family, law=law, draw=draw, arm=arm, phase=phase,
                                active=active is not None, offered_share=OPERATIONAL * (score['value'] - floor) / width if score else 0.,
                                fresh_harm=bool(score and score['harm']), fresh_exposed=bool(score and score['exposed']),
                                operational_losses=sum(when <= clock for when in outcome['live_losses']), paid=outcome['paid'],
                                approved=bool(repaired and repaired['approved'] and repaired['finish'] <= clock),
                                rejected=bool(repaired and repaired.get('proof') and repaired['proof']['rejected_unsafe']
                                              and repaired['finish'] <= clock),
                                fit_spent=budget['fit_finished'] - repaired['start'] if repaired else None,
                                audit_spent=repaired['finish'] - budget['fit_finished'] if repaired else None))
    return results


def summarize(rows):
    key = lambda row: (row['family'], row['law'], row['phase'], row['arm'])
    for (family, law, phase, arm), group in groupby(sorted(rows, key=key), key=key):
        values = list(group)
        counts = ('active', 'fresh_harm', 'fresh_exposed', 'operational_losses', 'paid', 'approved', 'rejected')
        durations = {}
        for name in ('fit_spent', 'audit_spent'):
            observed = [row[name] for row in values if row[name] is not None]
            durations[name] = mean(observed) if observed else None
        yield dict(family=family, law=law, phase=phase, arm=arm, draws=len(values), **durations,
                   offered_share=mean(row['offered_share'] for row in values),
                   **{name: sum(row[name] for row in values) for name in counts})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=16)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--panel', choices=PANELS, default='cue_role')
    args = parser.parse_args()
    if not 1 <= args.count <= 24:
        raise ValueError('select up to 24 new reset identities on the disclosed families')
    design = PANELS[args.panel]
    families = [family for family, spec in design.FAMILIES.items() if spec.qualified]
    selected = product(families, LAWS, design.DRAWS[64:64 + args.count])
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [item for result in pool.map(partial(compare, panel=args.panel), selected, chunksize=1) for item in result]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    write_csv(args.output / 'cells.csv', list(summarize(rows)))

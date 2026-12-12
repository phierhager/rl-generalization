"""Replay matched gain and harm audits with different assignment probabilities."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import groupby
from pathlib import Path
from statistics import mean, median

from confirmatory.study import write_csv
from wide_transfer import feedback_role_panel as design
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.feedback_role_guard import ARMS as SCOPE_ARMS, guarded_policy
from wide_transfer.feedback_role_study import normalized_lease
from wide_transfer.gain_allocation import ARMS, collect, verify
from wide_transfer.protected_prefix_evidence import audit_prefix
from wide_transfer.protected_prefix_repair import AUDIT_TAIL
from wide_transfer.protected_repair_quality_development import source_cases


STRESSES = ('ordinary', 'weak_gain', 'forced_risk')


def run(family, law, seed, lease, maximum, arm, stress, reject_unsafe):
    world = design.Episodes(family, law, 0, f'allocate-certification:{seed}')
    if stress == STRESSES[2]:
        world.forced = False, True
    try:
        floor, horizon = world.baseline, world.interface.horizon
        reference = DeadlineController(design.reference(world))
        baseline, tested = (guarded_policy(reference, ticket, horizon) for ticket in (None, lease))
        augmented = EvidenceEpisodes(world, world.read_before_action)

        def score(trial):
            raw = design.raw_return(world, trial)
            return floor + .2 * (raw - floor) if stress == STRESSES[1] else raw

        audit_seed = f'allocate-assignment:{seed}'
        audit = collect(augmented, baseline, tested, maximum, maximum * (horizon + 1), audit_seed,
                        floor, AUDIT_TAIL, arm, score, reject_unsafe=reject_unsafe)
        if audit is None:
            raise ValueError('the protected comparison did not preserve its original audit reserve')
        verify(audit, maximum, audit_seed, floor, AUDIT_TAIL, arm, reject_unsafe=reject_unsafe)
        if arm == ARMS[0] and not audit.rejected:
            prefix = audit_prefix(audit.episodes, floor, AUDIT_TAIL)
            if prefix.joint != (world.spent if audit.approved else None):
                raise ValueError('the balanced allocation changed the existing prefix decision')
        offered = [item for item in audit.episodes if item.candidate]
        return dict(arm=arm, approved=audit.approved, rejected=audit.rejected, interactions=world.spent,
                    episodes=len(audit.episodes), mean_assignment=mean(audit.probabilities), candidate=len(offered),
                    exposed=sum(item.disagreement for item in offered), raw_losses=sum(item.value < floor for item in offered),
                    first_gain=audit.first_gain, first_harm=audit.first_harm, **audit.proof)
    finally:
        world.close()


def compare(row, stress, reject_unsafe):
    family, law, draw = row['family'], row['regime'], row['draw']
    record = row['arms'][SCOPE_ARMS[1]]
    repair, budget = record['repair'], record['budget']
    if repair is None or repair['scope_fit'] is None or repair['start'] < row['switch']:
        return ()
    scope = repair['scope_fit']
    scope_trials = (*scope['scope'], *scope['challenge'])
    cap = budget['audit_episodes'] - len(scope_trials)
    audit_start = budget['fit_finished'] + sum(1 + len(trace) for _, trace, _ in scope_trials)
    ticket = normalized_lease(scope['selected'])
    results = []
    for arm in ARMS:
        result = run(family, law, f'{family}:{law}:{draw}', ticket, cap, arm, stress, reject_unsafe)
        at_sample = result['approved'] and audit_start + result['interactions'] <= row['clocks'][0]
        at_final = result['approved'] and audit_start + result['interactions'] <= row['clocks'][1]
        results.append(dict(family=family, law=law, draw=draw, sampled=at_sample, final=at_final, **result))
    return results


def summarize(rows, reject_unsafe):
    key = lambda row: (row['family'], row['law'], row['arm'])
    for (family, law, arm), group in groupby(sorted(rows, key=key), key=key):
        cases = list(group)
        summary = dict(family=family, law=law, arm=arm, draws=len(cases), approvals=sum(row['approved'] for row in cases),
                       sampled=sum(row['sampled'] for row in cases), final=sum(row['final'] for row in cases),
                       raw_losses=sum(row['raw_losses'] for row in cases),
                       median_interactions=median(row['interactions'] for row in cases),
                       median_episodes=median(row['episodes'] for row in cases),
                       mean_assignment=mean(row['mean_assignment'] for row in cases),
                       median_gain=median(row['gain_lower'] for row in cases),
                       median_exposed_harm=median(row['exposed_harm_upper'] for row in cases))
        if reject_unsafe:
            summary['rejected'] = sum(row['rejected'] for row in cases)
        yield summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--stress', choices=STRESSES, default=STRESSES[0])
    parser.add_argument('--reject-unsafe', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.count <= 48:
        raise ValueError('select a positive count in the first strided block')
    assess = partial(compare, stress=args.stress, reject_unsafe=args.reject_unsafe)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [item for result in pool.map(assess, source_cases(args.source, args.count), chunksize=2) for item in result]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    write_csv(args.output / 'cells.csv', list(summarize(rows, args.reject_unsafe)))

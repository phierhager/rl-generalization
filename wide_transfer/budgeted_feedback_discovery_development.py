"""Compare protected cue-discovery budgets using disclosed repair predecessors."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import budgeted_feedback_discovery, feedback_composition, feedback_screen_reranking
from wide_transfer import feedback_role_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.feedback_composition_study import normalized_program
from wide_transfer.feedback_role_guard import ARMS as GUARDS, guarded_policy
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.protected_prefix_repair import qualify
from wide_transfer.protected_repair_quality_development import LAWS, RESETS, source_cases
from wide_transfer.repair_admission import RepairWindow
from wide_transfer.transport_learner import CheckedTrials


COLLECTORS = {'full_reserve': feedback_composition.collect, 'budgeted_discovery': budgeted_feedback_discovery.collect,
              'screen_reranking': feedback_screen_reranking.collect}


def scenario(family, law, seed, stage):
    world = design.Episodes(family, law, 0, f'feedback-budget:{stage}:{seed}')
    if not permits_exploration(world.interface, world.baseline):
        world.close()
        raise ValueError('the protected comparison requires a verified fallback')
    return world


def fit(collect, family, law, seed, parent, budget):
    world = scenario(family, law, seed, 'fit')
    try:
        reference = DeadlineController(design.reference(world))
        window = RepairWindow(CheckedTrials(world), world.interface.horizon + 1)
        window.deadline = budget
        raw = []

        def score(trial):
            raw.append(design.raw_return(world, trial))
            return raw[-1]

        receipt = collect(window, reference, parent, seed, world.baseline, score)
        if world.spent > budget or world.blocked:
            raise ValueError('a feedback fit exceeded its metered protected allowance')
        proposal = feedback_composition.select(parent, receipt, feedback_composition.ARMS[1], world.baseline)
        return receipt, proposal, world.spent, sum(value < world.baseline for value in raw)
    finally:
        world.close()


def cert_and_assess(family, law, seed, proposal, audit_count):
    world = scenario(family, law, seed, 'audit')
    try:
        ref = DeadlineController(design.reference(world))
        augmented = EvidenceEpisodes(world, world.read_before_action)
        checked = CheckedTrials(world)

        def score(trial):
            return design.raw_return(world, trial)

        active, _, proof, _, _, log = qualify(checked, augmented, ref, proposal, audit_count, seed, world.baseline,
                                             score, GUARDS[1])
        if world.blocked or world.spent > audit_count * (world.interface.horizon + 1):
            raise ValueError('the audit exceeded the original protected reserve')
        audit_spent = world.spent
    finally:
        world.close()
    world = scenario(family, law, seed, 'assessment')
    try:
        augmented = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        ref = DeadlineController(design.reference(world))
        horizon = world.interface.horizon
        policy = guarded_policy(ref, active, horizon)
        raw = []
        for _ in range(RESETS):
            trial = episode(augmented, world.spent + horizon + 1, policy)
            if trial.returned < world.baseline or world.blocked:
                raise ValueError('fresh assessment violated the independent paid floor')
            raw.append(design.raw_return(world, trial))
        return active is not None, audit_spent, proof, log, raw
    finally:
        world.close()


def compare(row, alternative):
    family, law, draw = row['family'], row['regime'], row['draw']
    seed = f'{family}:{law}:{draw}'
    archived = row['arms'][GUARDS[1]]
    repair, budget = archived['repair'], archived['budget']
    if repair is None or repair['parent'] is None or repair['start'] < row['switch']:
        return ()
    parent = normalized_program(repair['parent'])
    start = repair['feedback_start']
    remaining = budget['fit_deadline'] - start
    fit_results = {name: fit(COLLECTORS[name], family, law, seed, parent, remaining)
                   for name in ('full_reserve', alternative)}
    previous, revised = fit_results.values()
    if (alternative == 'budgeted_discovery' and previous[0] is not None
            and len(previous[0]['cues']) == feedback_composition.MAX_CUES and previous != revised):
        raise ValueError('the budgeted fit altered an original full two-cue comparison')
    results = []
    for name, (receipt, proposal, fit_spent, fit_losses) in fit_results.items():
        approved, audit_spent, proof, audit, fresh = cert_and_assess(family, law, seed, proposal, budget['audit_episodes'])
        floor = row['baseline']['value']
        sampled = approved and start + fit_spent + audit_spent <= row['clocks'][0]
        share = OPERATIONAL * (mean(fresh) - floor) / (row['ceiling'] - floor)
        results.append(dict(family=family, law=law, draw=draw, arm=name, fit=receipt is not None,
                            cues=len(receipt['cues']) if receipt is not None else 0,
                            proposal_rules=len(proposal[1][-1]) if feedback_composition.followup_program(proposal) else 0,
                            fit_spent=fit_spent, fit_losses=fit_losses, audit_spent=audit_spent, approved=approved,
                            audit_episodes=proof['audit_episodes'], audit_gain=proof['lower_gain'],
                            audit_harm=proof['harm_upper'], audit_conditional_harm=proof['conditional_harm_upper'],
                            protected_raw_losses=sum(value < floor for _, _, value, _, _, _ in audit['episodes']),
                            fresh_raw_losses=sum(value < floor for value in fresh), sampled=sampled,
                            sampled_share=share if sampled else 0., final_share=share))
    return results


def summarize(rows, alternative):
    metrics = ('fit', 'cues', 'proposal_rules', 'fit_spent', 'fit_losses', 'audit_spent', 'approved', 'audit_gain',
               'protected_raw_losses', 'fresh_raw_losses', 'sampled', 'sampled_share', 'final_share')
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law in LAWS:
            for name in ('full_reserve', alternative):
                group = [row for row in rows if (row['family'], row['law'], row['arm']) == (family, law, name)]
                if not group:
                    raise ValueError('a disclosed family and law had no matched repair predecessor')
                yield dict(family=family, law=law, arm=name, retained_draws=len(group),
                           **{metric: mean(row[metric] for row in group) for metric in metrics})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--alternative', choices=('budgeted_discovery', 'screen_reranking'), default='budgeted_discovery')
    args = parser.parse_args()
    if not 1 <= args.count <= 48:
        raise ValueError('select a positive count in the first strided block')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for comparison in pool.map(partial(compare, alternative=args.alternative),
                                               source_cases(args.source, args.count), chunksize=2)
                for row in comparison]
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    write_csv(args.output / 'cells.csv', list(summarize(rows, args.alternative)))

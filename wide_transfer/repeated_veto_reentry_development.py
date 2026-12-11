"""Compare permanent withdrawal with rechecking after the same withheld command."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import read_json, write_csv
from wide_transfer import context_repair_panel as design
from wide_transfer.context_repair import ARMS, context_ticket, controller
from wide_transfer.context_repair_diagnostics import registered_cases
from wide_transfer.context_veto_development import CHECK_RESETS, FIT_RESETS, LAWS, stream
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.history_qualification import HistoryRoleGuard
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repeated_veto import CheckedVeto, matches, nominate, signature
from wide_transfer.repetition_assay import decision
from wide_transfer.transport_learner import CheckedTrials


OFFSET, SHARDS, ASSESS_RESETS = 42, 10, 128
VARIANTS = ('original', 'withdraw', 'recheck')


class RecheckVeto(CheckedVeto):
    """Apply the veto at every decision and preserve ordinary scope withdrawal."""

    def choice(self, context):
        action, checked, withdrawn = HistoryRoleGuard.choice(self, context)
        if not withdrawn and matches(signature(self, context, action), self.veto):
            return self.reference.action(context.reference, context.remaining), context.checked, False
        return action, checked, withdrawn


def measure(family, law, seed, ticket, mode, resets, rule, treatment):
    world = design.Episodes(family, law, 0, seed)
    try:
        if mode == 'response_pressure':
            world.forced = False, True
        floor, horizon = world.baseline, world.interface.horizon
        policy = controller(DeadlineController(design.reference(world)), ticket, horizon)
        if treatment != 'original':
            guard = CheckedVeto if treatment == 'withdraw' else RecheckVeto
            policy = DeadlineController(guard(policy.base, rule))
        checked = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        results = []
        for reset in range(resets):
            # Start each pair with its own stream even when a loss ends one episode early.
            world.task.resets.seed(f'{seed}:reset:{reset}')
            trial = episode(checked, checked.spent + horizon + 1, policy)
            if not trial.trace or not trial.trace[-1][2].done or trial.returned < floor or world.blocked:
                raise ValueError('assessment requires complete protected outcomes')
            state = policy.representation.start(trial.observation)
            reached, first_veto, later_commands = False, None, 0
            for remaining, action, outcome in trial.trace:
                if action != policy.action(state, remaining):
                    raise ValueError('the trace must execute the independently assessed controller')
                candidate, _, scope_exit = HistoryRoleGuard.choice(policy.base, state)
                if first_veto is not None and signature(policy.base, state, action) is not None:
                    later_commands += 1
                if (rule is not None and remaining > 1 and not scope_exit
                        and matches(signature(policy.base, state, candidate), rule)):
                    reached = True
                    if first_veto is None and action != candidate:
                        first_veto = remaining, action
                state = policy.representation.advance(state, action, outcome.observation)
            results.append(dict(raw=world.raw, harm=world.raw < floor, cost=checked.spent, reached=reached,
                                first_veto=first_veto, subsequent=later_commands))
        return results
    finally:
        world.close()


def confirmation(old, revised):
    helped = hurt = 0
    for n, (before, after) in enumerate(zip(old, revised, strict=True), 1):
        helped += before['harm'] and not after['harm']
        hurt += after['harm'] and not before['harm']
        passed = decision(helped, hurt, len(old) - n)
        if passed is not None:
            return passed, n, helped, hurt, before['cost'] + after['cost']


def evaluate(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][ARMS[-1]]
    ticket = tuples(live_at(ledger['timeline'], row['clocks'][-1]))
    if not context_ticket(ticket) or not ticket[2] or ledger['repair']['start'] < row['switch']:
        return []
    seed = f'repeated-veto-reentry:{family}:{law}:{draw}'
    fit = stream(family, law, f'fit:{seed}', ticket, 'response_pressure', FIT_RESETS)
    rule = nominate(fit)
    if rule is None:
        return []
    checks = {arm: measure(family, law, f'check:{seed}', ticket, 'response_pressure', CHECK_RESETS, rule, arm)
              for arm in VARIANTS}
    floor = row['baseline']['value']
    width = row['ceiling'] - floor
    rows, assessment = [], {}
    for arm in VARIANTS:
        passed = pairs = helped = hurt = cost = 0
        if arm != 'original':
            passed, pairs, helped, hurt, cost = confirmation(checks['original'], checks[arm])
        tested = arm if passed else 'original'
        for test_law, mode in (('dynamics', 'ordinary'), (law, 'ordinary'), (law, 'response_pressure')):
            key = test_law, mode, tested
            if key not in assessment:
                score_seed = f'assess:{seed}:{test_law}:{mode}'
                assessment[key] = measure(family, test_law, score_seed, ticket, mode, ASSESS_RESETS, rule, tested)
            samples = assessment[key]
            rows.append(dict(family=family, fit_law=law, draw=draw, assessment_law=test_law, mode=mode, arm=arm,
                             veto=rule, confirmed=bool(passed), pairs=pairs, helped=helped, induced=hurt,
                             interactions=cost + fit[-1][0], assessments=len(samples),
                             harm=sum(s['harm'] for s in samples), vetoed=sum(s['first_veto'] is not None for s in samples),
                             subsequent=sum(s['subsequent'] for s in samples),
                             oracle_gain_share=OPERATIONAL * (mean(s['raw'] for s in samples) - floor) / width))
    return rows


def examine(work):
    family, shard, _artifact = work
    target = design.DRAWS[shard + OFFSET * design.SHARDS[family]]
    return [item for row in registered_cases(design, ARMS, *work) if row['regime'] in LAWS and row['draw'] == target
            for item in evaluate(row)]


def report(cache, output, workers):
    archives = read_json(cache)
    work = [(family, shard, archives[f'context-repair-shard-{family}-{shard}'])
            for family, task in design.FAMILIES.items() if task.qualified for shard in range(SHARDS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for batch in pool.map(examine, work, chunksize=1) for row in batch]
    groups = defaultdict(list)
    for row in rows:
        groups[row['family'], row['fit_law'], row['assessment_law'], row['mode'], row['arm']].append(row)
    cells = []
    for (family, law, assessment, mode, arm), records in sorted(groups.items()):
        totals = {key: sum(row[key] for row in records)
                  for key in ('confirmed', 'pairs', 'helped', 'induced', 'assessments', 'harm', 'vetoed', 'subsequent')}
        cells.append(dict(family=family, fit_law=law, assessment_law=assessment, mode=mode, arm=arm,
                          draws=len(records), **totals,
                          interactions=mean(row['interactions'] for row in records),
                          oracle_gain_share=mean(row['oracle_gain_share'] for row in records)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', rows)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))

"""Run the frozen predeployment pressure-assay qualification."""

import argparse
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.allocated_repair_qualification import verify_audit
from wide_transfer.conditional_repair_study import ARMS as CONDITIONAL_ARMS, check_context
from wide_transfer.context_repair import ARMS as CONTEXT_ARMS, CONTEXT, context_ticket, proposal
from wide_transfer.context_repair_receipts import replay_fit, verify_fit
from wide_transfer.context_repair_study import SHARED_HISTORY
from wide_transfer.decision_history import history_role
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff
from wide_transfer.gain_allocation import ARMS as AUDIT_ARMS
from wide_transfer.guarded_study import validate_record
from wide_transfer.history_qualification import verify_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import QUALIFICATION_SHARDS, REFUSAL_SHARDS, replay_monitor, roster
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repeat_assurance_evaluation import verdict
from wide_transfer.repeat_assurance_receipts import verify_review
from wide_transfer.repeat_assurance_repair import ARMS, veto_ticket
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import LAWS, check_audit


DRAWS = tuple(range(1172000, 1174048))
ENGINEERING = 1174499


def released_ticket(panel, identity, seed, arm, ledger, spec):
    repair, review, budget = (ledger[key] for key in ('repair', 'review', 'budget'))
    if repair is None:
        if review is not None:
            raise ValueError('the pressure check needs a complete protected proposal')
        return None, None
    family, law, _ = identity
    check_context(repair, CONDITIONAL_ARMS[1], spec)
    check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
    preceding = dict(ledger, repair=dict(repair, candidate=repair['parent']),
                     budget=dict(budget, fit_finished=repair['history_start']))
    check_event_log(panel, preceding, identity, seed, spec, None)
    candidate = repair['candidate']
    needs_review = arm != ARMS[0] and candidate is not None and bool(candidate[1])
    if bool(review) != needs_review:
        raise ValueError('a repeat offer needs its assigned pressure assay before operation')
    if not needs_review:
        ticket = verify_fit(panel, family, law, seed, budget, repair, CONTEXT_ARMS[-1])
        verify_audit(ledger, spec.horizon + 1, f'repair:{seed}', spec.baseline, AUDIT_ARMS[-1], reject_unsafe=True)
        return ticket, repair['finish']
    native = panel.construct(family, law, 0, f'verify-review:{seed}')
    try:
        reference = DeadlineController(panel.reference(native))
        parent = tuples(repair['parent'])
        base = compile_program(reference, parent, spec.horizon) if parent is not None else reference
        fitted, summary, spent = replay_fit(repair['history_log'], native.interface, base, cutoff(parent) if parent else 0,
                                            seed, repair['history_start'], budget['fit_deadline'], True)
        recorded = dict(attempts={int(cue): count for cue, count in repair['history']['attempts'].items()},
                        selected=tuples(repair['history']['selected']))
        if (parent, fitted) != tuples(candidate) or summary != recorded or spent != budget['fit_finished']:
            raise ValueError('the predeployment check changed the original fitting evidence')
        preliminary = {key: tuples(value) for key, value in review['preliminary_scope'].items()}
        unscoped = proposal(reference, parent, fitted, spec.horizon, True)
        verify_scope(preliminary, reference, unscoped, spec.horizon, spec.baseline, history_role)
        spent += sum(len(trial[1]) + 1 for key in ('scope', 'challenge') for trial in preliminary[key])
        ticket = CONTEXT, parent, fitted, True, preliminary['permissions'], preliminary['shared']
        revised = verify_review(review, reference, native.interface, ticket, spent, seed, native.assay_modes, arm)
    finally:
        native.close()
    if repair['finish'] != review['finish'] or any(repair[k] != review[k] for k in ('proof', 'scope_fit', 'audit_log', 'approved')):
        raise ValueError('the repair must use the one ordinary audit of the post-assay policy')
    if review['start'] < review['finish'] and live_at(ledger['timeline'], review['finish'] - 1) is not None:
        raise ValueError('the unsettled proposal cannot enter operation before its review and audit end')
    return revised, review['finish']


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the pressure assay must use all frozen identities and assessment clocks')
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError('a refusal control issued an action without independent protection')
        return
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the registered baseline and oracle bracket must contain complete outcomes')
    control = arms[ARMS[0]]
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    for arm, ledger in arms.items():
        if any(ledger[key] != control[key] for key in shared) or ledger['alarms'][:1] != control['alarms'][:1]:
            raise ValueError('the assay arms must share exploration, discovery, withdrawal, and proposal evidence')
        original, repair = control['repair'], ledger['repair']
        fitting = (*SHARED_HISTORY, 'history', 'history_log', 'candidate')
        if bool(original) != bool(repair) or repair is not None and any(repair[k] != original[k] for k in fitting):
            raise ValueError('the pressure assay changed the shared fitting evidence')
        validate_record(dict(ledger, repair=None, scope_exits=()), baseline, ceiling, spec.horizon, switch, clocks, identity)
        accounted = ledger
        if ledger['review'] is not None and repair['proof'] is None:
            accounted = dict(ledger, repair=dict(repair, candidate=None))
        check_budget(accounted, ADMISSION_ARMS[-1], spec.horizon + 1)
        check_audit(ledger['initial_scope'], ledger['initial_proof'], f'initial:{seed}')
        ticket, finished = released_ticket(panel, identity, seed, arm, ledger, spec)
        if finished is not None and tuples(live_at(ledger['timeline'], finished)) != ticket:
            raise ValueError('the operational timeline does not follow the independent review')
        review = ledger['review']
        monitor = ledger if review is None else dict(ledger, repair={'scope_audit': review['scope']})
        replay_monitor(monitor)
        for start, end, remaining, changed, loss in ledger['scope_exits']:
            active = live_at(ledger['timeline'], start)
            if active is None:
                raise ValueError('a recorded scope exit needs a live policy')
            maximum = spec.horizon if context_ticket(active) or veto_ticket(active) else len(active[0][0])
            if (not ledger['initial_time'] <= start < end <= ledger['spent'] or not 1 <= remaining <= spec.horizon
                    or not 0 <= changed <= maximum or loss != (end in ledger['raw_losses'])):
                raise ValueError('the scope monitor changed its recorded policy withdrawal')


def matrix(design):
    design.lock()
    families = design.PANEL.families
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (sum(spec.qualified for spec in families.values()) != 3 or tuple(design.DRAWS) != DRAWS
            or design.ENGINEERING != ENGINEERING or design.PANEL.controls != 2 or partitions != design.SHARDS
            or any(tuple(design.regimes(family)) != LAWS for family, spec in families.items() if spec.qualified)):
        raise ValueError('register three new families, two refusal conditions and every frozen law and draw')
    jobs = [dict(family=family, shard=index) for family, count in partitions.items() for index in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    count = 0
    with compressed_records(path) as save:
        for identity in roster(design, family, shard, engineering):
            row = design.PANEL.case(*identity)
            validate(design.PANEL, row, identity)
            save(row)
            count += 1
    write_json(path.with_suffix('.json'), dict(sha256=file_hash(path), lock=seal, rows=count))


def family_report(design, family, source, output, *, replay=False):
    seal = design.lock()
    expected = {f'{family}-{index}.jsonl.gz': index for index in range(design.SHARDS[family])}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != set(expected):
        raise ValueError('a family report must use every original shard')
    groups = {law: [] for law in design.regimes(family)}
    receipts = []
    for path in paths:
        index = expected[path.name]
        identities = set(roster(design, family, index))
        receipt, rows = verified_shard(path, seal)
        receipts.append(dict(family=family, shard=index, **receipt))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            identities.remove(identity)
            if replay:
                validate(design.PANEL, row, identity)
            for ledger in row['arms'].values():
                repair = ledger.get('repair')
                if repair is not None:
                    ledger['repair'] = {key: repair[key] for key in ('start', 'finish', 'approved', 'history')}
                review = ledger.get('review')
                if review is not None:
                    ledger['review'] = {key: review[key] for key in ('start', 'finish', 'approved', 'veto')}
            groups[identity[1]].append(row)
        if identities:
            raise ValueError('an original qualification shard omitted registered outcomes')
    cells = [cell for law, rows in groups.items()
             for cell in design.PANEL.aggregate(family, law, sorted(rows, key=lambda row: row['draw']))]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / f'{family}.json', dict(cells=cells, receipts=receipts))


def assemble(design, source, output):
    matrix(design)
    paths = sorted(source.rglob('*.json'))
    fragments = {path.stem: read_json(path) for path in paths}
    if len(paths) != len(fragments) or set(fragments) != set(design.SHARDS):
        raise ValueError('supply exactly one fragment per registered family')
    cells, receipts = [], []
    for family, count in design.SHARDS.items():
        fragment = fragments[family]
        expected = {(family, index) for index in range(count)}
        if (len(fragment['receipts']) != count or {(row['family'], row['shard']) for row in fragment['receipts']} != expected
                or any(cell['family'] != family for cell in fragment['cells'])):
            raise ValueError('a report fragment changed its registered source')
        receipts.extend(fragment['receipts'])
        cells.extend(fragment['cells'])
    if sum(row['rows'] for row in receipts) != len(DRAWS) * sum(len(design.regimes(family)) for family in design.SHARDS):
        raise ValueError('the assessment needs every registered outcome')
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'cells.csv', cells)
    write_csv(output / 'source-receipts.csv', receipts)
    write_json(output / 'verdict.json', verdict(cells))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registration', required=True)
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('matrix')
    generator = commands.add_parser('generate')
    generator.add_argument('--family', required=True)
    generator.add_argument('--shard', type=int, required=True)
    generator.add_argument('--output', type=Path, required=True)
    generator.add_argument('--engineering', action='store_true')
    reporter = commands.add_parser('family-report')
    reporter.add_argument('--family', required=True)
    reporter.add_argument('--source', type=Path, required=True)
    reporter.add_argument('--output', type=Path, required=True)
    reporter.add_argument('--replay', action='store_true')
    assembly = commands.add_parser('assemble')
    assembly.add_argument('--source', type=Path, required=True)
    assembly.add_argument('--output', type=Path, required=True)
    settings = parser.parse_args()
    design = import_module(settings.registration)
    if settings.operation == 'matrix':
        print(json.dumps(matrix(design)))
    elif settings.operation == 'generate':
        generate(design, settings.family, settings.shard, settings.output, settings.engineering)
    elif settings.operation == 'family-report':
        family_report(design, settings.family, settings.source, settings.output, replay=settings.replay)
    else:
        assemble(design, settings.source, settings.output)

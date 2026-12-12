"""Validate and aggregate the registered context allocation comparison."""

import argparse
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.allocated_repair_qualification import verify_audit
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.context_repair import ARMS, context_ticket
from wide_transfer.context_repair_evaluation import verdict
from wide_transfer.context_repair_receipts import verify_fit
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.gain_allocation import ARMS as AUDIT_ARMS
from wide_transfer.guarded_study import validate_record
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import QUALIFICATION_SHARDS, REFUSAL_SHARDS, replay_monitor, roster
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import LAWS, check_audit


DRAWS = tuple(range(1168000, 1170048))
ENGINEERING = 1170399
SHARED_HISTORY = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled',
                  'event_start', 'event_evidence', 'parent', 'history_start', 'context')


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the context comparison changed its registered identity or clocks')
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError('an unprotected environment issued a task command')
        return
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the reference and feasible oracle must preserve their registered payoff bounds')
    control = arms[ARMS[0]]
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    for arm, ledger in arms.items():
        repair, budget, timeline = (ledger[key] for key in ('repair', 'budget', 'timeline'))
        if (any(ledger[key] != control[key] for key in shared) or ledger['alarms'][:1] != control['alarms'][:1]
                or bool(repair) != bool(control['repair'])):
            raise ValueError('the comparison must share discovery, alarm, and repair admission')
        if repair is not None and any(repair[key] != control['repair'][key] for key in SHARED_HISTORY):
            raise ValueError('the context comparison changed shared predecessor evidence')
        if repair is not None:
            preceding = control['repair']['history_log']
            log = repair['history_log']
            if any(log[key] != preceding[key] for key in ('discovery', 'discovery_end', 'selected', 'rounds')):
                raise ValueError('the context strategies changed common discovery or planned quota')
            balanced = arms[ARMS[1]]['repair']
            if arm == ARMS[-1] and (log != balanced['history_log'] or repair['candidate'] != balanced['candidate']):
                raise ValueError('repeated execution changed the balanced fitting evidence')
        validate_record(dict(ledger, repair=None, scope_exits=()), baseline, ceiling, spec.horizon, switch, clocks, identity)
        check_budget(ledger, ADMISSION_ARMS[1], spec.horizon + 1)
        check_audit(ledger['initial_scope'], ledger['initial_proof'], f'initial:{seed}')
        replay_monitor(ledger)
        for start, end, remaining, changed, loss in ledger['scope_exits']:
            active = live_at(timeline, start)
            if active is None:
                raise ValueError('a withdrawal requires a live audited controller')
            maximum = spec.horizon if context_ticket(active) else len(active[0][0])
            if (not ledger['initial_time'] <= start < end <= ledger['spent'] or not 1 <= remaining <= spec.horizon
                    or not 0 <= changed <= maximum or loss != (end in ledger['raw_losses'])):
                raise ValueError('a guarded withdrawal changed its supported history')
        if repair is None:
            continue
        if live_at(timeline, repair['start']) is not None or repair['approved'] != bool(repair['proof'] and repair['proof']['approved']):
            raise ValueError('a new release needs a fresh approved audit after withdrawal')
        check_context(repair, CONTEXT_ARMS[1], spec)
        check_substitute(dict(repair, candidate=repair['scheduled']), SUBSTITUTE_ARMS[1], spec, identity, None)
        before = dict(ledger, repair=dict(repair, candidate=repair['parent']),
                      budget=dict(budget, fit_finished=repair['history_start']))
        check_event_log(panel, before, identity, seed, spec, None)
        ticket = verify_fit(panel, family, law, seed, budget, repair, arm)
        verify_audit(ledger, spec.horizon + 1, f'repair:{seed}', spec.baseline, AUDIT_ARMS[2], reject_unsafe=True)
        if tuples(live_at(timeline, repair['finish'])) != ticket:
            raise ValueError('the repaired controller did not reproduce its certified scope and release time')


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

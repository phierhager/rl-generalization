"""Run and replay the registered metered-lease qualification."""

import argparse
from dataclasses import asdict
from importlib import import_module
import json
from pathlib import Path

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer import repeat_assurance_study as prior
from wide_transfer.lease_retention_evaluation import verdict
from wide_transfer.lease_retention_gate import replay_retention, retained
from wide_transfer.lease_retention_transfer import ARMS


DRAWS = tuple(range(1176000, 1178048))
ENGINEERING = 1178499
QUALIFICATION_SHARDS, REFUSAL_SHARDS = prior.QUALIFICATION_SHARDS, prior.REFUSAL_SHARDS


def reviewed_ticket(panel, identity, switch, seed, arm, ledger, spec):
    repair, review, retention, budget = (ledger[k] for k in ('repair', 'review', 'retention', 'budget'))
    fitted_repeat = bool(repair and repair['candidate'] and repair['candidate'][1])
    if (retention is not None) != (arm == ARMS[-1] and fitted_repeat):
        raise ValueError('a newly fitted repeat must enter exactly its assigned review')
    if retention is None:
        return prior.released_ticket(panel, identity, seed, ARMS[0], ledger, spec)
    family, law, _ = identity
    prior.check_context(repair, prior.CONDITIONAL_ARMS[1], spec)
    prior.check_substitute(dict(repair, candidate=repair['scheduled']), prior.SUBSTITUTE_ARMS[1], spec, identity, None)
    preceding = dict(ledger, repair=dict(repair, candidate=repair['parent']),
                     budget=dict(budget, fit_finished=repair['history_start']))
    prior.check_event_log(panel, preceding, identity, seed, spec, None)
    native = panel.construct(family, law, switch, f'verify-review:{seed}')
    try:
        reference = prior.DeadlineController(panel.reference(native))
        parent = prior.tuples(repair['parent'])
        base = prior.compile_program(reference, parent, spec.horizon) if parent is not None else reference
        fitted, summary, spent = prior.replay_fit(
            repair['history_log'], native.interface, base, prior.cutoff(parent) if parent else 0, seed,
            repair['history_start'], budget['fit_deadline'], True)
        recorded = dict(attempts={int(cue): count for cue, count in repair['history']['attempts'].items()},
                        selected=prior.tuples(repair['history']['selected']))
        if (parent, fitted) != prior.tuples(repair['candidate']) or summary != recorded or spent != budget['fit_finished']:
            raise ValueError('the metered review must use the unchanged repair fit and its charge')
        preliminary = {key: prior.tuples(value) for key, value in retention['preliminary_scope'].items()}
        unscoped = prior.proposal(reference, parent, fitted, spec.horizon, True)
        prior.verify_scope(preliminary, reference, unscoped, spec.horizon, spec.baseline, prior.history_role)
        spent += sum(len(trial[1]) + 1 for key in ('scope', 'challenge') for trial in preliminary[key])
        tentative = prior.CONTEXT, parent, fitted, True, preliminary['permissions'], preliminary['shared']
        native.spent = spent
        ticket, scope = replay_retention(retention, native.pressure_capability(), reference, tentative,
                                         spec.horizon, spent, f'review:{seed}', spec.baseline)
        needs_fallback = ticket is None and retention['status'] != 'mode_mismatch'
        if bool(review) != needs_fallback:
            raise ValueError('a false pressure declaration must not enter the fallback review')
        if needs_fallback:
            if review['preliminary_scope'] != retention['preliminary_scope']:
                raise ValueError('the fallback review must preserve its original scoped candidate')
            ticket = prior.verify_review(review, reference, native.interface, tentative,
                                         retention['finish'], seed, native.assay_modes, ARMS[0])
    finally:
        native.close()
    finish = retention['finish'] if review is None else review['finish']
    expected = dict(approved=ticket is not None, proof=None, scope_fit=None, audit_log=None,
                    scope_audit=None if scope is None else asdict(scope))
    if review is not None:
        expected = {key: review[key] for key in ('approved', 'proof', 'scope_fit', 'audit_log')}
        expected['scope_audit'] = review['scope']
    if repair['finish'] != finish or any(repair[key] != value for key, value in expected.items()):
        raise ValueError('operations must follow the independently replayed audit exactly')
    if retention['start'] < finish and prior.live_at(ledger['timeline'], finish - 1) is not None:
        raise ValueError('a proposal cannot operate while it is under review')
    return ticket, finish


def check_service(ledger, ticket, finish, cap):
    requests, retirement, timeline = (ledger[k] for k in ('retention_times', 'lease_retired', 'timeline'))
    if not retained(ticket):
        if requests or retirement is not None or any(retained(policy) for _, policy in timeline):
            raise ValueError('a policy without an approved lease cannot use retained service')
        return
    candidate_times = {time for time, _ in requests}
    starts = (finish, *(end for _, end in requests))
    if (len(requests) > ticket[-1] or len(requests) != ledger['monitored_episodes'] - ledger['alarms'][0]['trial']
            or any(not start < time <= end <= ledger['spent'] or not 1 <= end - start <= 2 * cap
                   or not retained(prior.live_at(timeline, time - 1))
                   for start, (time, end) in zip(starts, requests))
            or any(time > finish and retained(prior.live_at(timeline, time - 1)) and time not in candidate_times
                   for time in set(ledger['live_times']) | set(ledger['raw_losses']))):
        raise ValueError('the retained controller used an unmetered candidate request')
    lease_losses = candidate_times & set(ledger['raw_losses'])
    if any(time != requests[-1][0] for time in lease_losses):
        raise ValueError('a below-floor request must end the lease')
    if retirement is not None:
        time, cause = retirement['time'], retirement['cause']
        if (time != starts[-1] or prior.live_at(timeline, time) is not None
                or cause not in ('expiry', 'contract') or (cause == 'expiry') != (len(requests) == ticket[-1])):
            raise ValueError('lease retirement must coincide with metered expiry or loss of its contract')
    elif len(requests) == ticket[-1] and prior.live_at(timeline, starts[-1]) is not None:
        raise ValueError('an exhausted lease cannot issue a new request')


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = prior.schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(ARMS)):
        raise ValueError('the evaluation must use both frozen arms and the original assessment clocks')
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError('a refusal control cannot issue actions without established protection')
        return
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the full baseline and witness must lie inside the registered oracle bracket')
    control = arms[ARMS[0]]
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    fitting = (*prior.SHARED_HISTORY, 'history', 'history_log', 'candidate')
    for arm, ledger in arms.items():
        original, repair = control['repair'], ledger['repair']
        if (any(ledger[key] != control[key] for key in shared) or ledger['alarms'][:1] != control['alarms'][:1]
                or bool(original) != bool(repair) or repair is not None and any(repair[k] != original[k] for k in fitting)):
            raise ValueError('the lease option cannot change the shared exploration, withdrawal, or fitting evidence')
        prior.validate_record(dict(ledger, repair=None, scope_exits=()), baseline, ceiling, spec.horizon, switch, clocks, identity)
        accounted = ledger
        if repair is not None and repair['proof'] is None and (ledger['review'] is not None or ledger['retention'] is not None):
            accounted = dict(ledger, repair=dict(repair, candidate=None))
        prior.check_budget(accounted, prior.ADMISSION_ARMS[-1], spec.horizon + 1)
        prior.check_audit(ledger['initial_scope'], ledger['initial_proof'], f'initial:{seed}')
        ticket, finish = reviewed_ticket(panel, identity, switch, seed, arm, ledger, spec)
        if finish is not None and prior.tuples(prior.live_at(ledger['timeline'], finish)) != ticket:
            raise ValueError('release time and approved ticket must agree with the ledger')
        check_service(ledger, ticket, finish, spec.horizon + 1)
        prior.replay_monitor(ledger)
        for start, end, remaining, changed, loss in ledger['scope_exits']:
            if (prior.live_at(ledger['timeline'], start) is None or not ledger['initial_time'] <= start < end <= ledger['spent']
                    or not 1 <= remaining <= spec.horizon or not 0 <= changed <= spec.horizon
                    or loss != (end in ledger['raw_losses'])):
                raise ValueError('a scope exit must follow the registered withdrawal monitor')


def matrix(design):
    design.lock()
    families = design.PANEL.families
    partitions = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (sum(spec.qualified for spec in families.values()) != 3 or tuple(design.DRAWS) != DRAWS
            or design.ENGINEERING != ENGINEERING or design.PANEL.controls != 2 or partitions != design.SHARDS
            or any(tuple(design.regimes(family)) != prior.LAWS for family, spec in families.items() if spec.qualified)):
        raise ValueError('register three fresh families, two refusal cases, and every prespecified law and draw')
    jobs = [dict(family=family, shard=index) for family, count in partitions.items() for index in range(count)]
    return dict(include=sorted(jobs, key=lambda job: (job['shard'], job['family'])))


def generate(design, family, shard, output, engineering):
    seal = design.lock()
    output.mkdir(parents=True, exist_ok=True)
    path = output / f'{family}-{shard}.jsonl.gz'
    count = 0
    with compressed_records(path) as save:
        for identity in prior.roster(design, family, shard, engineering):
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
        raise ValueError('a family report must use every authentic shard')
    groups = {law: [] for law in design.regimes(family)}
    receipts = []
    for path in paths:
        index = expected[path.name]
        identities = set(prior.roster(design, family, index))
        receipt, rows = prior.verified_shard(path, seal)
        receipts.append(dict(family=family, shard=index, **receipt))
        for row in rows:
            identity = row['family'], row['regime'], row['draw']
            identities.remove(identity)
            if replay:
                validate(design.PANEL, row, identity)
            for ledger in row['arms'].values():
                if ledger.get('repair') is not None:
                    ledger['repair'] = {key: ledger['repair'][key] for key in ('start', 'finish', 'approved', 'history')}
                retention = ledger.get('retention')
                if retention is not None:
                    retention.pop('trials', None)
                    retention.pop('preliminary_scope')
            groups[identity[1]].append(row)
        if identities:
            raise ValueError('a qualification shard omitted frozen cases')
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
        raise ValueError('the held-out scores need every frozen case')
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

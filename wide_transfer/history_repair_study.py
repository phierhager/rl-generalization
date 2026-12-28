"""Replay the protected historical decisions and audit a registered family roster."""

import argparse
from collections import Counter, defaultdict
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from random import Random

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records
from wide_transfer.allocated_repair_qualification import verify_audit
from wide_transfer.conditional_repair_study import ARMS as CONTEXT_ARMS, check_context
from wide_transfer.decision_history import MAX_CUES, MEMORY, MIN_ROUNDS, ROUNDS, discover, fit, history_role, probe_actions, recipe
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_allocation_study import check_log as check_event_log
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import DISCOVERY, cutoff, restore_trial
from wide_transfer.gain_allocation import ARMS as AUDIT_ARMS
from wide_transfer.guarded_study import validate_record
from wide_transfer.history_qualification import verify_scope
from wide_transfer.history_repair import HISTORY, METHODS, history_ticket, proposal
from wide_transfer.history_repair_evaluation import verdict
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.protected_prefix_study import QUALIFICATION_SHARDS, REFUSAL_SHARDS, replay_monitor, roster
from wide_transfer.recourse_substitute import ARMS as SUBSTITUTE_ARMS
from wide_transfer.recourse_substitute_study import check_substitute
from wide_transfer.repair_admission import ARMS as ADMISSION_ARMS
from wide_transfer.repair_admission_study import check_budget
from wide_transfer.reset_role_evaluation import schedule
from wide_transfer.scope_monitor_study import LAWS, check_audit
from wide_transfer.trajectory_screen_development import follows


DRAWS = tuple(range(1164800, 1166848))
ENGINEERING = 1167199
SHARED_HISTORY = ('start', 'selection', 'primary', 'screen', 'recourse', 'substitution', 'scheduled', 'event_start',
                  'event_evidence', 'parent', 'history_start', 'history_log', 'context')


def tuples(value):
    if isinstance(value, (list, tuple)):
        return tuple(map(tuples, value))
    return value


def verify_history(panel, identity, seed, budget, repair, method):
    family, law, _ = identity
    native = panel.construct(family, law, 0, f'verify-history:{seed}')
    try:
        reference = DeadlineController(panel.reference(native))
        interface = native.interface
    finally:
        native.close()
    horizon, floor = interface.horizon, interface.fixed_retreat
    parent = tuples(repair['parent'])
    base = compile_program(reference, parent, horizon) if parent is not None else reference
    start = cutoff(parent) if parent else 0
    actions = probe_actions(interface)
    trials = (budget['fit_deadline'] - repair['history_start']) // (horizon + 1) - DISCOVERY
    capacity = min(MAX_CUES, trials // (MIN_ROUNDS * len(actions)))
    log = repair['history_log']
    if bool(log) != (capacity >= 1):
        raise ValueError('a protected history fit must preserve its independent audit reserve')
    records, attempts, frequencies = defaultdict(list), Counter(), Counter()
    charged = 0
    if log:
        discovery = tuples(log['discovery'])
        if len(discovery) != DISCOVERY or any(not follows(base, restore_trial(entry)) for entry in discovery):
            raise ValueError('the discovery observations must follow the fixed predecessor')
        cues, frequencies = discover(discovery, base, start, capacity)
        cells = list(product(cues, actions))
        rounds = min(ROUNDS, trials // len(cells)) if cells else 0
        interventions = tuples(log['interventions'])
        if len(interventions) != rounds * len(cells):
            raise ValueError('the history screen changed its protected assignment count')
        calls = iter(interventions)
        rng = Random(f'observed-history:{seed}')
        for index in range(rounds):
            rng.shuffle(cells)
            for option in cells:
                cue, action, history, value, used = next(calls)
                if ((cue, action) != option or not 0 <= value <= 1 or not 2 <= used <= horizon + 1
                        or history is not None and not 1 <= len(history) <= MEMORY):
                    raise ValueError('the history screen changed an assigned command or incomplete episode')
                attempts[cue] += 1
                if history is not None:
                    records[cue].append((history, action, value, index % 2))
                charged += used
        charged += sum(len(entry[1]) + 1 for entry in discovery)
    expected_fit = budget['fit_finished'] - repair['history_start']
    rules, selected = fit(records, attempts, frequencies, floor, seed, method)
    fitted = recipe(rules, selected, frequencies)
    metadata = repair['history']
    if (charged != expected_fit or {int(key): count for key, count in metadata['attempts'].items()} != attempts
            or tuples(metadata['selected']) != selected):
        raise ValueError('the historical responses failed to reproduce from their protected trials')
    offered = (parent, fitted) if parent is not None or fitted[1] else None
    if tuples(repair['candidate']) != offered:
        raise ValueError('each approved history candidate must match the frozen screening rule')
    if offered is not None:
        scope = repair['scope_fit']
        scope = dict(scope, permissions=tuples(scope['permissions']))
        verify_scope(scope, reference, proposal(reference, parent, fitted, horizon), horizon, floor, history_role)
        ticket = (HISTORY, parent, fitted, scope['permissions'], scope['shared'])
        return ticket if repair['approved'] else None
    return None


def validate(panel, row, identity):
    family, law, draw = identity
    seed = f'{panel.namespace}:{family}:{draw}'
    switch, clocks = schedule(seed)
    arms = row['arms']
    if (identity != (row['family'], row['regime'], row['draw']) or row['switch'] != switch
            or tuple(row['clocks']) != clocks or set(arms) != set(METHODS)):
        raise ValueError('the historical decision comparison changed its registered case or clocks')
    spec = panel.families[family]
    if not spec.qualified:
        if any(arm != dict(refused=True, spent=0) for arm in arms.values()):
            raise ValueError('an unprotected environment issued a task command')
        return
    baseline, witness, ceiling = row['baseline'], row['witness'], row['ceiling']
    if (ceiling != panel.ceiling(family, law) or not spec.baseline <= baseline['minimum'] <= baseline['value'] <= ceiling <= 1.
            or not spec.baseline <= witness['minimum'] <= witness['value'] <= ceiling):
        raise ValueError('the reference and feasible oracle must preserve their registered payoff bounds')
    control = arms[METHODS[0]]
    shared = ('initial_time', 'selected', 'initial_proof', 'initial_scope')
    for method, ledger in arms.items():
        repair, budget, timeline = (ledger[key] for key in ('repair', 'budget', 'timeline'))
        if (any(ledger[key] != control[key] for key in shared) or ledger['alarms'][:1] != control['alarms'][:1]
                or bool(repair) != bool(control['repair'])):
            raise ValueError('the comparison must share discovery, alarm, and repair admission')
        if repair is not None and any(repair[key] != control['repair'][key] for key in SHARED_HISTORY):
            raise ValueError('the history feature changed the common protected interventions')
        validate_record(dict(ledger, repair=None, scope_exits=()), baseline, ceiling, spec.horizon, switch, clocks, identity)
        check_budget(ledger, ADMISSION_ARMS[1], spec.horizon + 1)
        check_audit(ledger['initial_scope'], ledger['initial_proof'], f'initial:{seed}')
        replay_monitor(ledger)
        for start, end, remaining, changed, loss in ledger['scope_exits']:
            active = live_at(timeline, start)
            if active is None:
                raise ValueError('a withdrawal requires a live audited controller')
            plan = active[1] if history_ticket(active) else active[0]
            maximum = len(plan[0]) if plan is not None else 0
            maximum += 2 * history_ticket(active)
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
        ticket = verify_history(panel, identity, seed, budget, repair, method)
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


def family_report(design, family, source, output):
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
        family_report(design, settings.family, settings.source, settings.output)
    else:
        assemble(design, settings.source, settings.output)

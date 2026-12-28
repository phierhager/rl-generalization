"""Register the live comparison with a repair admission held in reserve."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_quality_repair_reserve_development as development
from wide_transfer import postedit_candidate_supply_development as prior
from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'quality-repair-reserve-study'
LOCK, FIXTURE = (ROOT / f'wide_transfer/{BASE}-{suffix}.json' for suffix in ('lock', 'engineering'))
VERIFICATION = 'wide_transfer/postedit-candidate-supply-development-verification.json'
SOURCES = ('WIDE_TRANSFER_QUALITY_REPAIR_RESERVE_STUDY.md', f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/quality_repair_reserve_study.py', 'wide_transfer/live_quality_repair_reserve_development.py',
           'wide_transfer/live_role_quality_challenger_development.py', 'wide_transfer/disclosed_role_conditioned_credit.py',
           'wide_transfer/disclosed_ordered_roles_development.py', 'wide_transfer/disclosed_role_scope_expansion.py',
           VERIFICATION, FIXTURE.relative_to(ROOT).as_posix())
FAMILIES, NOMINATIONS, REFUSAL = prior.FAMILIES, prior.NOMINATIONS, prior.REFUSAL
regimes, Episodes, reference, ceiling = prior.regimes, prior.Episodes, prior.reference, prior.ceiling
BASELINE, LEGACY, REACTIVE, PRIMARY, LEARNER = ARMS = development.ARMS
DRAWS, ENGINEERING, SHARDS = tuple(range(2328000, 2328384)), development.RESERVED, 12
NAMESPACE = 'registered-disclosed-quality-repair-reserve'
LATE, ADVERSE = prior.LATE, prior.ADVERSE
harness = prior.harness


def evaluate_case(_module, identity):
    shared, traces = None, {}
    with patch.object(development, 'NAMESPACE', NAMESPACE):
        for arm in ARMS:
            header, trace = development.collect(identity, arm)
            if shared is not None and shared != header:
                raise ValueError('require paired edit times and assessment clocks')
            shared, traces[arm] = header, trace
    return dict(shared, arms=traces)


def cell(panel, rows, arm):
    with patch.multiple(prior, ARMS=ARMS, CONTROL=LEGACY, ARCHIVE=REACTIVE, PRIMARY=PRIMARY):
        result = prior.cell(panel, rows, arm)
    if result['family'] == REFUSAL:
        return result
    counts = dict(voluntary_selected=0, orphaned_upgrades=0, reserved_slot_violations=0, fresh_approvals=0,
                  fresh_final=0, additional_fit_charge=0)
    for row in rows:
        trace, change = row['arms'][arm], row['switch']
        probes = trace.get('quality_challengers', ())
        fitted = trace['trials']
        selected = [probe for probe in probes if probe['stage'] == 'selected']
        admissions = {trial['start']: trial for trial in fitted}
        handoffs = {probe['handoff'] for probe in selected if probe.get('handoff') in admissions}
        if any(admissions[start]['approval'] and not admissions[start]['repair_challenges'] for start in handoffs):
            raise ValueError('a voluntary approval must retain independent pressure evidence')
        counts['voluntary_selected'] += len(selected)
        counts['orphaned_upgrades'] += len(selected) - len(handoffs)
        if arm in (PRIMARY, LEARNER):
            counts['reserved_slot_violations'] += sum(sum(trial['start'] < start for trial in fitted) + 1 >=
                                                      len(development.LEASE_ALLOWANCES) for start in handoffs)
        counts['additional_fit_charge'] += sum(receipt[2] for probe in probes for receipt in probe['source'])
        counts['fresh_approvals'] += any(trial['start'] >= change and trial['approval'] and trial['repair_challenges']
                                         for trial in fitted)
        if trace['scores']['final']['active']:
            latest = max((trial for trial in fitted if trial['approval'] and trial['finish'] <= row['clocks']['final']),
                         key=lambda trial: trial['finish'])
            counts['fresh_final'] += latest['start'] >= change and bool(latest['repair_challenges'])
    return dict(result, **counts)


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law, arm in product(regimes(family), ARMS)}
    if len(cells) != len(expected) or {(r['family'], r['law'], r['arm']) for r in cells} != expected:
        raise ValueError('require the complete disclosed reserve comparison')
    public = [r for r in cells if r['family'] != REFUSAL]
    nominees = [r for r in public if NOMINATIONS[r['family']] == r['law']]
    corrected = [r for r in nominees if r['arm'] == PRIMARY]
    legacy = {r['family']: r for r in nominees if r['arm'] == LEGACY}
    recovered = sorted(r['family'] for r in corrected if min(r[f'{phase}_lift'] for phase in LATE) >= .05
                       and r['fresh_final'] >= legacy[r['family']]['fresh_final'] + .10 * r['draws'])
    outcomes = {arm: {target: sorted(r['family'] for r in nominees if r['arm'] == arm
                                     and all(r[f'{phase}_joint_{target}'] for phase in LATE)) for target in (80, 90)}
                for arm in ARMS}
    early = {arm: {target: sorted(r['family'] for r in nominees if r['arm'] == arm and r[f'early_joint_{target}'])
                   for target in (80, 90)} for arm in ARMS}
    reserved = [r for r in public if r['arm'] in (PRIMARY, LEARNER)]
    gates = dict(recovery=len(recovered) >= 2,
                 no_orphaned_upgrade=all(r['reserved_slot_violations'] == r['orphaned_upgrades'] == 0 for r in reserved),
                 early_joint_80=len(early[PRIMARY][80]) == len(NOMINATIONS),
                 late_joint_80=len(outcomes[PRIMARY][80]) == len(NOMINATIONS),
                 learned_late_joint_80=len(outcomes[LEARNER][80]) >= 2,
                 harm=all(r['unconditional_upper'] <= .05 and r['conditional_upper'] is not None
                          and r['conditional_upper'] <= .05 for r in public),
                 withdrawal=all(r['adverse_active_upper'] <= .05 for r in public if r['law'] in ADVERSE),
                 scope=all(r['scope_failures'] == r['paid_losses'] == 0 for r in public),
                 refusal=all(r['refused'] == r['draws'] and r['refusal_upper'] <= .05
                             for r in cells if r['family'] == REFUSAL),
                 preservation=all(r[f'{phase}_lift'] >= -.05 for r in public if r['law'] == 'stationary'
                                  and r['arm'] == PRIMARY for phase in LATE))
    return dict(passed=all(gates.values()), gates=gates, recovered=recovered, early_joint=early, late_joint=outcomes)


def manifest():
    baseline = read_json(ROOT / VERIFICATION)
    if (baseline['registration'] != prior.lock() or baseline['histories'] != baseline['byte_exact']
            or baseline['matched_draws'] != 6912):
        raise ValueError('require the independently verified starting comparison')
    return dict(prior=baseline['registration'], report=baseline['report_sha256'], namespace=NAMESPACE,
                arms=list(ARMS), engineering=ENGINEERING, first_draw=DRAWS[0], last_draw=DRAWS[-1], shards=SHARDS,
                sources={file: file_hash(ROOT / file) for file in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered protected repair comparison changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('require a registered case and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard)
            for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def fixture(output, workers):
    cases = [(family, law, ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(partial(evaluate_case, __name__), cases)
        write_json(output, {f"{row['family']}:{row['law']}": signature(row) for row in rows})


def verify_engineering(directory):
    observed = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as stream:
            line, = stream
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, ENGINEERING):
            raise ValueError('require the original reserved engineering identity')
        if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
            raise ValueError('the reserved check violated the evidence scope')
        if family == REFUSAL and any(trace.get('refused') is not True or trace['spent'] != 0
                                     for trace in row['arms'].values()):
            raise ValueError('the reserved refusal case must have zero spend')
        observed[f'{family}:{law}'] = signature(row)
    if observed != read_json(FIXTURE):
        raise ValueError('the hosted engineering fixture differs from the sealed records')


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS,
                        evaluate_case=evaluate_case, harness=harness)


def registration():
    panel = import_module(__name__)
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=partial(evaluate_case, __name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster,
                          cell=partial(cell, panel), verdict=verdict)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    commands.add_parser('check-engineering').add_argument('--directory', type=Path, required=True)
    build = commands.add_parser('fixture')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--workers', type=int, default=4)
    generate = commands.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--output', type=Path, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    assembly = commands.add_parser('assemble')
    assembly.add_argument('--source', type=Path, required=True)
    assembly.add_argument('--output', type=Path, required=True)
    replay = commands.add_parser('verify')
    replay.add_argument('--sources', type=Path, required=True)
    replay.add_argument('--report', type=Path)
    replay.add_argument('--output', type=Path, required=True)
    replay.add_argument('--workers', type=int, default=4)
    cfg = vars(parser.parse_args())
    operation = cfg.pop('command')
    panel = import_module(__spec__.name)
    if operation == 'seal':
        write_json(LOCK, panel.manifest())
        print(panel.lock())
    elif operation == 'matrix':
        print(json.dumps(dict(include=panel.matrix())))
    elif operation == 'fixture':
        panel.fixture(**cfg)
    elif operation == 'check-engineering':
        panel.verify_engineering(**cfg)
    elif operation == 'verify':
        cfg['sources'] = read_json(cfg['sources'])
        cfg['report'] = read_json(cfg['report']) if cfg['report'] else None
        with patch.object(audit, 'design', panel):
            audit.verify(**cfg)
    else:
        with panel.registration():
            operation = harness.generate if operation == 'generate' else harness.assemble
            operation(**cfg)

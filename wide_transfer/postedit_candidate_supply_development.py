"""Measure how much late gain an existing post-edit search can recover with a supplied candidate."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
from importlib import import_module
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_serial_readout_transfer_external as source
from wide_transfer import verify_live_inventory_scope_transfer_external_report as audit
from wide_transfer.verified_native_routing_support import signature
from wide_transfer.verify import ROOT


BASE = 'postedit-candidate-supply-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
FIXTURE = ROOT / f'wide_transfer/{BASE}-engineering.json'
PREVIOUS = 'wide_transfer/live-serial-readout-transfer-external-verification.json'
SOURCES = ('WIDE_TRANSFER_POSTEDIT_CANDIDATE_SUPPLY_DEVELOPMENT.md',
           f'.github/workflows/wide-transfer-{BASE}.yml',
           'wide_transfer/postedit_candidate_supply_development.py', FIXTURE.relative_to(ROOT).as_posix(), PREVIOUS)
FAMILIES, NOMINATIONS, REFUSAL = source.FAMILIES, source.NOMINATIONS, source.REFUSAL
Episodes, reference, ceiling = source.Episodes, source.reference, source.ceiling
CONTROL, ARCHIVE, PRIMARY = ARMS = 'learned_serial', 'supplied_stationary', 'supplied_current'
MODE, NAMESPACE = 'supplied_public_policy', 'disclosed-postedit-candidate-supply'
ENGINEERING, SHARDS = 2325399, 8
DRAWS = tuple(range(2325400, 2325784))
ADVERSE = 'aliased', 'misdirected'
PHASES, LATE = ('early', 'sampled', 'final'), ('sampled', 'final')
service, runner = source.study.live, source.study.replicated
harness, core = source.study.harness, service.CORE


class Witness:
    guards, table = {}, {}

    def __init__(self, family, law, baseline):
        self.family, self.law = family, law
        task = object.__new__(source.TASKS[family])
        self.policy = source.witness(SimpleNamespace(task=task), law)
        self.fallback, self.representation = baseline.fallback, self

    def start(self, observation):
        return self.advance(None, self.fallback, observation)

    def advance(self, state, command, observation):
        try:
            if state is None:
                return self.policy.representation.start(observation)
            return self.policy.representation.advance(state, command, observation)
        except (TypeError, ValueError, IndexError, KeyError):
            return None

    def action(self, state, remaining, abort=False):
        if state is None or abort:
            return self.fallback
        try:
            return self.policy.action(state, remaining)
        except (TypeError, ValueError, IndexError, KeyError):
            return self.fallback

    def contradiction(self, state, command, outcome):
        return not outcome.done and self.advance(state, command, outcome.observation) is None

    @property
    def specification(self):
        return (((core.TAG, MODE, (self.family, self.law)), ()),)


original_restore = service.restore


def restore(underlying, baseline, horizon, rules, *, evidence=False):
    if rules and tuple(rules[0][0][:2]) == (core.TAG, MODE):
        return core.DeadlineController(Witness(*rules[0][0][2], baseline))
    return original_restore(underlying, baseline, horizon, rules, evidence=evidence)


class Attempt(service.Attempt):
    def __init__(self, *args, diagnostic, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostic = diagnostic

    def propose(self, trials, baseline, commands, seed):
        world = trials.world
        if world.spent < world.switch or world.regime == 'stationary':
            return super().propose(trials, baseline, commands, seed)
        current = 'dynamics' if world.regime in ADVERSE else world.regime
        law = 'stationary' if self.diagnostic == ARCHIVE else current
        proposals = service.ordered.phase.proposals
        propose, sample, before = proposals.propose, trials.sample, len(self.events)
        bank, witness = None, None

        def remember(data, allowed, reference_policy, horizon, floor, stream):
            nonlocal bank
            candidates, shape = propose(data, allowed, reference_policy, horizon, floor, stream)
            bank = candidates
            return candidates, shape

        def screen(actor, stage):
            nonlocal witness
            if bank is not None and stage == 'observation_binding_return_screen' and actor is bank['fresh']:
                if witness is None:
                    witness = core.DeadlineController(Witness(world.family, law, baseline))
                    bank['fresh'] = witness
                return sample(witness, stage)
            return sample(actor, stage)

        with patch.object(proposals, 'propose', remember), patch.object(trials, 'sample', screen):
            rules, status = super().propose(trials, baseline, commands, seed)
        if len(self.events) > before:
            self.events[-1].update(witness_offered=witness is not None, witness_nominated=bool(rules and rules[0][0][1] == MODE))
        return rules, status


def regimes(family):
    if family == REFUSAL:
        return source.regimes(family)
    return ('stationary', NOMINATIONS[family], *ADVERSE)


def evaluate_case(_module, identity):
    header, traces = None, {}
    with patch.multiple(service, panel=source, NAMESPACE=NAMESPACE):
        for arm in ARMS:
            if arm == CONTROL:
                current, trace = service.collect(identity, service.PRIMARY)
            else:
                with patch.multiple(service, Attempt=partial(Attempt, diagnostic=arm), restore=restore):
                    current, trace = service.collect(identity, service.PRIMARY)
            if header is not None and current != header:
                raise ValueError('the diagnostic arms must share the concealed clock and assessment roster')
            if trace.get('refused') or identity[1] == 'stationary':
                if CONTROL in traces and trace != traces[CONTROL]:
                    raise ValueError('the post-edit candidate supply changed a stationary or refused trace')
            else:
                match_before_edit(traces.get(CONTROL, trace), trace, current['switch'])
            header, traces[arm] = current, trace
    return dict(header, arms=traces)


def match_before_edit(control, treatment, switch):
    for key in ('binding_events', 'trials'):
        old = [row for row in control[key] if row['start'] < switch]
        new = [row for row in treatment[key] if row['start'] < switch]
        if old != new:
            raise ValueError('candidate supply leaked before the device changed law')


def candidate_stages(row, trace):
    switch = row['switch']
    events = [event for event in trace['binding_events'] if event['start'] >= switch]
    starts = {event['start'] for event in events if event.get('witness_nominated')}
    approvals = [trial for trial in trace['trials'] if trial['start'] in starts and trial['approval']]
    if any(not trial['repair_challenges'] for trial in approvals):
        raise ValueError('a supplied post-edit candidate must pass the independent repair checks')
    stage = dict(postedit_screens=bool(events), witness_screened=any(event.get('witness_offered') for event in events),
                 witness_nominated=bool(starts), witness_approved=bool(approvals))
    for phase in PHASES:
        active = trace['scores'][phase]['active']
        observed = [trial for trial in trace['trials'] if trial['approval'] and trial['finish'] <= row['clocks'][phase]]
        latest = max(observed, key=lambda trial: trial['finish'], default=None)
        if active and latest is None:
            raise ValueError('the active policy must have a preceding approval')
        stage[f'{phase}_fresh_witness'] = bool(active and latest['start'] in starts)
    stage['first_approval_delay'] = min((trial['finish'] - switch for trial in approvals), default=None)
    return stage


def cell(panel, rows, arm):
    if rows[0]['family'] == REFUSAL:
        rows = [dict(row, arms={name: {key: value for key, value in trace.items()
                                     if key != 'inventory_offers' or value != []}
                                for name, trace in row['arms'].items()}) for row in rows]
    with (patch.multiple(runner, ARMS=ARMS, CONTROL=CONTROL, FIXED=ARCHIVE, PRIMARY=PRIMARY),
          patch.object(runner.prior.disclosed, 'CONTROL', CONTROL)):
        result = runner.cell(panel, rows, arm)
    if result['family'] == REFUSAL:
        return result
    stages = [candidate_stages(row, row['arms'][arm]) for row in rows]
    counts = {key: sum(row[key] for row in stages) for key, value in stages[0].items() if isinstance(value, bool)}
    delays = [row['first_approval_delay'] for row in stages if row['first_approval_delay'] is not None]
    return dict(result, **counts, mean_first_witness_delay=mean(delays) if delays else None)


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law, arm in product(regimes(family), ARMS)}
    if len(cells) != len(expected) or {(row['family'], row['law'], row['arm']) for row in cells} != expected:
        raise ValueError('require all preregistered disclosed conditions')
    protected = [row for row in cells if row['family'] != REFUSAL]
    nominated = [row for row in protected if row['arm'] == PRIMARY and NOMINATIONS[row['family']] == row['law']]
    refusals = [row for row in cells if row['family'] == REFUSAL]
    stationary = [row for row in protected if row['law'] == 'stationary']
    adverse = [row for row in protected if row['law'] in ADVERSE]
    late = {target: sorted(row['family'] for row in nominated if all(row[f'{phase}_joint_{target}'] for phase in LATE))
            for target in (80, 90)}
    early = {target: sorted(row['family'] for row in nominated if row[f'early_joint_{target}']) for target in (80, 90)}
    recovered = sorted(row['family'] for row in nominated if row['family'] in late[80]
                       and row['final_fresh_witness'] >= .5 * row['draws']
                       and all(row[f'{phase}_lift'] >= .05 for phase in LATE))
    law_specific = sorted(row['family'] for row in nominated if row['family'] in recovered
                          and all(row[f'{phase}_lift_vs_grouped'] >= .05 for phase in LATE))
    gates = dict(supply_recovers=len(recovered) >= 3, law_specific=len(law_specific) >= 2,
                 early_joint_80=len(early[80]) == len(NOMINATIONS), late_joint_80=len(late[80]) == len(NOMINATIONS),
                 harm=all(row['conditional_upper'] is not None
                          and max(row['conditional_upper'], row['unconditional_upper']) <= .05 for row in protected),
                 scope=all(not (row['paid_losses'] or row['scope_failures']) for row in protected),
                 adverse_withdrawal=all(row['adverse_active_upper'] <= .05 for row in adverse),
                 stationary_alarm=all(row['alarm_upper'] <= .05 for row in stationary),
                 stationary_preservation=all(row['sampled_lift'] >= -.05 and row['final_lift'] >= -.05
                                             for row in stationary if row['arm'] == PRIMARY),
                 refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusals))
    return dict(passed=all(gates.values()), gates=gates, early_joint=early, late_joint=late,
                supported=recovered, law_specific=law_specific)


def manifest():
    previous = read_json(ROOT / PREVIOUS)
    if (previous['registration'] != source.lock() or previous['matched_draws'] != 15360 or previous['shards'] != 240
            or previous['histories'] != previous['byte_exact'] or previous['report'] != 17354888067):
        raise ValueError('require the independently verified external serial portfolio results')
    return dict(parent=previous['registration'], report=previous['report_sha256'], arms=list(ARMS), namespace=NAMESPACE,
                engineering=ENGINEERING, first_draw=DRAWS[0], last_draw=DRAWS[-1], shards=SHARDS,
                sources={file: file_hash(ROOT / file) for file in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered candidate supply, scorer or roster changed')
    return file_hash(LOCK)


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered diagnostic condition and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard)
            for family in FAMILIES for law, shard in product(regimes(family), range(shards))]


def fixture(output, workers):
    identities = [(family, law, ENGINEERING) for family in FAMILIES for law in regimes(family)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = pool.map(partial(evaluate_case, __name__), identities)
        digests = {f"{row['family']}:{row['law']}": signature(row) for row in rows}
    write_json(output, digests)


def verify_engineering(directory):
    digests = {}
    for job in matrix(1):
        family, law = job['task'], job['law']
        with gzip.open(directory / f'{family}-{law}-0.jsonl.gz', 'rt', encoding='utf-8') as stream:
            line, = stream
        row = json.loads(line)
        if (row['family'], row['law'], row['draw']) != (family, law, ENGINEERING):
            raise ValueError('require the exact reserved engineering identity')
        if any(trace.get('paid_loss') or trace.get('scope_failure') for trace in row['arms'].values()):
            raise ValueError('engineering changes violated the existing protected scope')
        if family == REFUSAL and any(trace.get('refused') is not True or trace['spent'] != 0
                                     for trace in row['arms'].values()):
            raise ValueError('the reserved refusal trace must abstain at zero cost')
        digests[f'{family}:{law}'] = signature(row)
    if digests != read_json(FIXTURE):
        raise ValueError('hosted engineering did not reproduce the complete reserved fixture')


study = SimpleNamespace(ENGINEERING=ENGINEERING, SHARDS=SHARDS, DRAWS=DRAWS, ARMS=ARMS,
                        evaluate_case=evaluate_case, harness=harness)


def registration():
    panel = import_module(__name__)
    trial = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=partial(evaluate_case, __name__))
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster,
                          cell=partial(cell, panel), verdict=verdict)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
    build = commands.add_parser('fixture')
    build.add_argument('--output', type=Path, required=True)
    build.add_argument('--workers', type=int, default=4)
    commands.add_parser('check-engineering').add_argument('--directory', type=Path, required=True)
    generate = commands.add_parser('generate')
    generate.add_argument('--family', required=True)
    generate.add_argument('--law', required=True)
    generate.add_argument('--shard', type=int, required=True)
    generate.add_argument('--output', type=Path, required=True)
    generate.add_argument('--engineering', action='store_true')
    generate.add_argument('--workers', type=int, default=2)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--source', type=Path, required=True)
    assemble.add_argument('--output', type=Path, required=True)
    verify = commands.add_parser('verify')
    verify.add_argument('--sources', type=Path, required=True)
    verify.add_argument('--report', type=Path)
    verify.add_argument('--output', type=Path, required=True)
    verify.add_argument('--workers', type=int, default=4)
    kwargs = vars(parser.parse_args())
    command = kwargs.pop('command')
    panel = import_module(__spec__.name)
    if command == 'seal':
        write_json(LOCK, panel.manifest())
        print(panel.lock())
    elif command == 'matrix':
        print(json.dumps(dict(include=panel.matrix())))
    elif command == 'fixture':
        panel.fixture(**kwargs)
    elif command == 'check-engineering':
        panel.verify_engineering(**kwargs)
    elif command == 'verify':
        kwargs['sources'] = read_json(kwargs['sources'])
        kwargs['report'] = read_json(kwargs['report']) if kwargs['report'] else None
        with patch.object(audit, 'design', panel):
            audit.verify(**kwargs)
    else:
        with panel.registration():
            operation = harness.generate if command == 'generate' else harness.assemble
            operation(**kwargs)


if __name__ == '__main__':
    main()

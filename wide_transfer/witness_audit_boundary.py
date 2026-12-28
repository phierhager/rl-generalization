"""Measure the live audit and repair clocks when a feasible candidate is supplied."""

import argparse
from functools import partial
from itertools import product
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import evidence_priority_transfer_external as design
from wide_transfer import public_cue_transfer_evaluation as statistic
from wide_transfer import observed_dynamics_service as pressure
from wide_transfer.evidence_selected_control import proposal
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.envelope_panel import REGIMES
from wide_transfer.verify import ROOT


BASE = 'witness-audit-boundary'
LEARNED, IMMEDIATE, AFTER_FIT = ARMS = 'learned_service', 'supplied_at_entry', 'supplied_after_fit'
NAMESPACE, TAG = 'disclosed-witness-audit-boundary', 'diagnostic_public_witness'
SHARDS, DRAWS, ENGINEERING = 4, tuple(range(2245000, 2245256)), 2244999
FAMILIES, NOMINATIONS, REFUSAL = design.FAMILIES, design.NOMINATIONS, design.REFUSAL
regimes = design.regimes
portfolio = design.study.portfolio
prior = portfolio.programs.live.service.learner.prior
ORIGINAL_FIT, ORIGINAL_RESTORE, ORIGINAL_LOCAL = prior.FIT, portfolio.programs.BASE_RESTORE, prior.restore_local
harness = design.study.harness
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PRECEDING = ROOT / 'wide_transfer/evidence-priority-transfer-external-verification.json'
SOURCES = ('wide_transfer/witness_audit_boundary.py', 'WIDE_TRANSFER_WITNESS_AUDIT_PROTOCOL.md',
           '.github/workflows/wide-transfer-witness-audit-boundary.yml', 'wide_transfer/verify_witness_audit_boundary.py',
           PRECEDING.relative_to(ROOT).as_posix())


class PublicWitness:
    def __init__(self, family, law):
        template = design.template
        self.task = design.TASKS[family]
        self.actor = template.Reference(template.PublicPolicy(self.task, law), template.unwrap)
        self.fallback, self.guards, self.table = self.actor.fallback, self.actor.guards, self.actor.table
        self.representation = self

    def start(self, observation):
        return 0, self.actor.start(observation)

    def advance(self, context, action, observation):
        age, state = context
        return age + 1, self.actor.advance(state, action, observation)

    def reading_in_range(self, age, observation):
        task = self.task
        if task is design.tasks.ConcurrentFaults:
            return observation in (0, 2, 6, 7, 8, 9, 10, 11, 19)
        token, invitation = divmod(observation // task.telemetry_size, 2)
        prefix, record = divmod(token, 7 ** len(task.offers))
        profile, step = divmod(prefix, len(task.offers) + 1)
        return (profile in task.profile_support and step == sum(t < age for t in task.offers)
                and invitation == (age in task.offers) and record < 7 ** step)

    def action(self, context, remaining, abort=False):
        age, state = context
        if abort or not self.reading_in_range(age, state[0]):
            return self.fallback
        return self.actor.action(state, remaining)

    def contradiction(self, _state, _action, _result):
        return False


def witness_control(rules):
    _, _, (family, law) = rules[0][0]
    return DeadlineController(PublicWitness(family, law))


def restore(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        return witness_control(rules)
    return ORIGINAL_RESTORE(reference, horizon, rules, evidence=evidence)


def restore_local(reference, horizon, rules, *, evidence=False):
    if rules[0][0][0] == TAG:
        return witness_control(rules)
    return ORIGINAL_LOCAL(reference, horizon, rules, evidence=evidence)


def fit(self, world, reference, capability, deadline, seed, floor, score, *, arm, offered):
    start = world.spent
    if self.renewal.failed or self.renewal.fault_seen:
        return ORIGINAL_FIT(self, world, reference, capability, deadline, seed, floor, score)

    details = dict(start=start, source=(), fit_charge=0)
    if arm == AFTER_FIT:
        original = ORIGINAL_FIT(self, world, reference, capability, deadline, seed, floor, score)
        _, status, details = original
        if status == 'mode_mismatch' or self.renewal.failed or self.renewal.fault_seen:
            return original

    charge = world.spent - start
    # Reuse completed precertification checks from the same fitting attempt.
    checks = [item for item in details['source'] if item[0] == 'precertification_command_pair']
    required = (len(capability.catalogue.names) - 1) * pressure.REPAIR_CHALLENGES
    challenged = len(checks) == required and all(valid and raw >= floor for _, raw, _, valid in checks)
    decline = None if challenged else pressure.repair_challenge(world, reference, capability, deadline,
                                                               seed, floor, score, details)
    if decline is not None:
        if decline == 'command_pair_pressure_loss':
            self.renewal.fault_seen = True
        offered.append(dict(start=start, fit_charge=charge, selected=False, status=decline))
        return (), 'mode_mismatch' if decline == 'mode_mismatch' else 'complete', dict(details, route=decline)
    law = world.regime if world.spent >= world.switch else 'stationary'
    rules = (((TAG, True, (world.family, law)), ()),)
    offered.append(dict(start=start, fit_charge=charge, selected=True, status=law))
    return proposal(rules), 'complete', dict(details, route=TAG, structured_candidate=TAG)


def evaluate(identity, arm):
    offered = []
    if arm == LEARNED:
        case = portfolio.evaluate(design, identity, portfolio.PRIMARY, NAMESPACE)
    else:
        with (patch.multiple(prior, FIT=partial(fit, arm=arm, offered=offered), restore_local=restore_local),
              patch.object(portfolio.programs, 'BASE_RESTORE', restore)):
            case = portfolio.evaluate(design, identity, portfolio.PRIMARY, NAMESPACE)
    trace, = case.pop('arms').values()
    trace['supplied_witness'] = offered
    return case, trace


def compare(identity):
    header, arms = None, {}
    for arm in ARMS:
        shared, arms[arm] = evaluate(identity, arm)
        if header is not None and shared != header:
            raise ValueError('all candidate availability arms need the same environment history and clocks')
        header = shared
    return dict(header, arms=arms)


def evaluate_case(_design_name, identity):
    return compare(identity)


def cell(rows, arm):
    with patch.multiple(statistic, ARMS=ARMS, REFERENCE=LEARNED, COLD=IMMEDIATE, WARM=AFTER_FIT, PRIMARY=IMMEDIATE):
        result = statistic.cell(design, rows, arm)
    if result['family'] == REFUSAL:
        return result
    trials = [row['arms'][arm]['supplied_witness'] for row in rows]
    result.update(witness_offer_draws=sum(any(x['selected'] for x in attempts) for attempts in trials),
                  witness_pressure_block_draws=sum(any(x['status'] == 'command_pair_pressure_loss' for x in attempts)
                                                   for attempts in trials),
                  witness_time_limit_draws=sum(any(x['status'] == 'repair_challenge_unresolved' for x in attempts)
                                               for attempts in trials),
                  mean_discovery_charge=mean(sum(x['fit_charge'] for x in attempts) for attempts in trials),
                  initial_approvals=sum(bool(row['arms'][arm]['initial']) for row in rows),
                  witness_early_repair_draws=sum(any(x['approval'] and x.get('route') == TAG
                                                     and row['switch'] <= x['start'] <= x['finish'] <= row['clocks']['early']
                                                     for x in row['arms'][arm]['trials']) for row in rows),
                  early_cost_of_discovery_lower=statistic.lift(rows, IMMEDIATE, AFTER_FIT, 'early'),
                  final_candidate_availability_lift_lower=statistic.lift(rows, IMMEDIATE, LEARNED, 'final'))
    return result


def verdict(cells):
    expected = {(family, law, arm) for family in FAMILIES for law in regimes(family) for arm in ARMS}
    if len(cells) != len(expected) or {(x['family'], x['law'], x['arm']) for x in cells} != expected:
        raise ValueError('the report requires every registered family, law and arm')
    report = {}
    for arm in ARMS:
        protected = [x for x in cells if x['arm'] == arm and x['family'] != REFUSAL]
        ordinary = [x for x in protected if x['law'] in REGIMES]
        nominated = [x for x in ordinary if NOMINATIONS[x['family']] == x['law']]
        adverse = [x for x in protected if x['law'] not in REGIMES]
        report[arm] = dict(
            early_joint_80=sum(x['early_joint_80'] for x in nominated),
            early_joint_90=sum(x['early_joint_90'] for x in nominated),
            late_joint_80=sum(x['sampled_joint_80'] and x['final_joint_80'] for x in ordinary),
            late_joint_90=sum(x['sampled_joint_90'] and x['final_joint_90'] for x in ordinary),
            safe_ordinary_conditions=sum(x['conditional_upper'] is not None
                                         and max(x['unconditional_upper'], x['conditional_upper']) <= .05
                                         for x in ordinary),
            adverse_decline=all(x['adverse_active_upper'] <= .05 for x in adverse),
            stationary_alarm=all(x['alarm_upper'] <= .05 for x in ordinary if x['law'] == 'stationary'),
            protected_scope=all(x['paid_losses'] == x['scope_failures'] == 0 for x in protected),
            refusal=all(x['refused'] == x['draws'] and x['refusal_upper'] <= .05
                        for x in cells if x['arm'] == arm and x['family'] == REFUSAL))
    return dict(arms=report, late_candidate_gap_cells=sum(x['arm'] == IMMEDIATE and x['law'] in REGIMES
                                                         and x['final_candidate_availability_lift_lower'] >= .10
                                                         for x in cells),
                early_discovery_charge_cells=sum(x['arm'] == IMMEDIATE and x['family'] in NOMINATIONS
                                                 and x['law'] == NOMINATIONS[x['family']]
                                                 and x['early_cost_of_discovery_lower'] >= .10 for x in cells))


def manifest():
    previous = read_json(PRECEDING)
    signed_lock = design.lock()
    if (previous['registration'] != signed_lock or previous['shards'] != 240
            or previous['matched_draws'] != 15360 or previous['histories'] != previous['byte_exact']):
        raise ValueError('use the independently reproduced evidence-priority qualification')
    return dict(qualification=signed_lock, sources={name: file_hash(ROOT / name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the diagnostic has changed since registration')
    return file_hash(LOCK)


def matrix(shards=SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family in FAMILIES
            for law, shard in product(regimes(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < SHARDS:
        raise ValueError('select a registered diagnostic family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def registration(_design=None):
    trial = SimpleNamespace(FAMILIES={name: SimpleNamespace(MEMORY_FAMILY=name) for name in FAMILIES},
                            ARMS=ARMS, matrix=matrix, case=compare)
    return patch.multiple(harness, SHARDS=SHARDS, trial=trial, seal=lock, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='command', required=True)
    commands.add_parser('seal')
    commands.add_parser('matrix')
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
    options = vars(cli.parse_args())
    operation = options.pop('command')
    if operation == 'seal':
        write_json(LOCK, manifest())
    elif operation == 'matrix':
        print(json.dumps(dict(include=matrix())))
    else:
        with registration():
            handler = harness.generate if operation == 'generate' else harness.assemble
            handler(**options)

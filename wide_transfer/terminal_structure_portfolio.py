"""Spend checked transition experience on reachable outcomes when rewards are sparse."""

from contextlib import contextmanager
from hashlib import sha256
import json
from random import Random
from unittest.mock import patch
from weakref import WeakKeyDictionary

from wide_transfer import live_terminal_repair as repair
from wide_transfer import source_geometry_portfolio as previous
from wide_transfer import terminal_outcome_steering as steering
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.transport_learner import CheckedTrials


base, credit, entry = previous.base, previous.credit, previous.entry
MODE = 'validated_terminal_outcome'


class TerminalReady(Exception):
    def __init__(self, structure, evidence):
        self.structure, self.evidence = structure, evidence


def terminal_rules(structure, target):
    return (((credit.TAG, MODE, (structure, target)), ()),)


def query(world, reference, capability, structure, deadline, seed, floor, score):
    width, _, _, size, _ = structure
    order = Random(f'{seed}:terminal').sample(range(size), min(size, steering.SEARCH_LIMIT))
    ordinary = capability.catalogue.ordinary
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    start, ledger, selected = world.spent, [], None
    for target in order:
        if world.spent+world.interface.horizon+1 > deadline:
            break
        control = DeadlineController(steering.Policy(reference, (structure, target), True))
        trial, estimate, charge, valid = authenticated_reset(world, reader, control, ordinary, floor, score)
        history = repair.observations(trial)
        last = history[-1][3] if history else None
        reached = last//width if type(last) is int and 0 <= last < width*size else None
        ledger.append((target, reached, estimate, charge, valid))
        if not valid or estimate < floor:
            break
        if estimate > floor and reached is not None:
            selected = reached
            break
    if world.spent-start != sum(row[3] for row in ledger):
        raise ValueError('the terminal objective screen must meter its protected executions')
    proof = dict(size=size, goal=selected, resets=tuple(ledger), charge=world.spent-start)
    return selected, proof


def intercept(previous_graph, build, arm, model, world, reference, capability, deadline, seed, floor, score):
    collect = credit.collect
    commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
    structure, observation = None, None

    def collect_until_ready(*args, **kwargs):
        reset = credit.authenticated_reset
        records, charges = [], []

        def capture(*values, **options):
            trial, raw, used, valid = reset(*values, **options)
            charges.append((raw, used, valid))
            if valid and raw >= floor:
                records.append(repair.observations(trial))
            if (len(records) == steering.SCOUTS and len(charges) == steering.SCOUTS
                    and all(payoff == floor for payoff, _, _ in charges) and world.discovery_scope):
                candidate, evidence = steering.fit(records, commands, capability.substitute)
                if candidate:
                    raise TerminalReady(candidate, evidence)
            return trial, raw, used, valid

        try:
            with patch.object(credit, 'authenticated_reset', capture):
                return collect(*args, **kwargs)
        except TerminalReady as ready:
            nonlocal structure, observation
            structure, observation = ready.structure, ready.evidence
            source = sha256(json.dumps(records, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            return None, dict(status='terminal_structure', receipts=tuple(charges), fingerprint=source,
                              visits=sum(map(len, records)))

    with patch.object(credit, 'collect', collect_until_ready):
        proposals, status, fitted = previous_graph(build, arm, model, world, reference, capability, deadline, seed,
                                                    floor, score)
    if structure is None or proposals or status != 'complete':
        return proposals, status, fitted
    if not world.discovery_scope:
        raise ValueError('terminal discovery requires the authenticated neutral fitting scope')
    goal, evidence = query(world, reference, capability, structure, deadline, seed, floor, score)
    charged = fitted['fit_charge']+evidence['charge']
    fitted = dict(fitted, fit_charge=charged, terminal_model=observation, terminal_screen=evidence)
    if any(not valid or value < floor for _, _, value, _, valid in evidence['resets']):
        return (), 'mode_mismatch', fitted
    proposals = ((0., credit.TAG, terminal_rules(structure, goal)),) if goal is not None else ()
    return proposals, status, fitted


def from_archive(world, reference, capability, deadline, seed, floor, score, saved):
    builder = repair.Repair(True)
    builder.admitted = saved
    options, status, fit = builder.fit(world, reference, capability, deadline, seed, floor, score)
    proof = dict(start=fit['start'], fit_charge=fit['fit_charge'], global_charge=0, scope_charge=0,
                 terminal_repair=fit)
    if options and options[0][2][0][0][0] == repair.TAG:
        structure, goal = options[0][2][0][0][2]
        options = ((0., credit.TAG, terminal_rules(structure, goal)),)
    else:
        options = ()
    return options, status, proof


def verify_attempts(receipt, floor, cap, seed):
    archived = None
    for index, attempt in enumerate(receipt['attempts']):
        fitted, rules = attempt['fitted'], attempt['rules']
        scope = fitted.get('terminal_screen')
        transport = fitted.get('terminal_repair')
        if scope is not None:
            source, ledger = fitted['transition_fit'], scope['resets']
            if (source['status'] != 'terminal_structure' or len(source['receipts']) != steering.SCOUTS
                    or any(value != floor or not valid for value, _, valid in source['receipts'])
                    or not 8 <= scope['size'] <= 72):
                raise ValueError('goal discovery requires the authenticated zero-payoff transition cohort')
            order = Random(f'{seed}:{index}:terminal').sample(range(scope['size']),
                                                             min(scope['size'], steering.SEARCH_LIMIT))
            evidence = [(target, result, value, charge, valid) for target, result, value, charge, valid in ledger]
            if ([row[0] for row in evidence] != order[:len(evidence)]
                    or scope['charge'] != sum(row[3] for row in evidence)
                    or scope['charge']+source['charge'] > fitted['fit_charge']
                    or any(not 0. <= value <= 1. or not 1 <= charge <= cap
                           for _, _, value, charge, _ in evidence)):
                raise ValueError('the terminal queries must follow the frozen order and budget')
            positives = [result for _, result, value, _, valid in evidence
                         if result is not None and value > floor and valid]
            goal = positives[0] if positives else None
            if (goal != scope['goal'] or len(positives) > 1
                    or goal is not None and (not rules or rules[0][0][1] != MODE or rules[0][0][2][1] != goal)):
                raise ValueError('a terminal proposal must follow its first authenticated positive outcome')
        if transport is not None:
            checks = (*transport['checks'], *transport['source'], *transport['searches'])
            if (archived is None or archived[0][0][1] != MODE or transport['start'] != attempt['start']
                    or sum(row[2] for row in checks) != fitted['fit_charge']
                    or any(not 1 <= charge <= cap for _, _, charge, _ in checks)
                    or rules is not None and (not repair.valid(checks, floor) or transport['goal'] != rules[0][0][2][1])):
                raise ValueError('terminal repair requires an earlier release and independently charged evidence')
        if attempt['approved']:
            archived = rules


@contextmanager
def configured():
    with previous.configured():
        archive = WeakKeyDictionary()
        build = previous.scheduler.graph_build
        restore, bank = credit.restore, base.transition.bank
        authorize, verify = entry.short_admission, entry.verify_admission
        original_verify = base.transition.verify_attempts

        def graph(build_policy, arm, model, world, reference, cap, deadline, seed, floor, score):
            saved = archive.get(world)
            if saved is None:
                return intercept(build, build_policy, arm, model, world, reference, cap, deadline, seed, floor, score)
            return from_archive(world, reference, cap, deadline, seed, floor, score, saved)

        def restore_mode(reference, horizon, rules, *, evidence=False):
            if rules[0][0][1] == MODE:
                return DeadlineController(steering.Policy(reference, rules[0][0][2], evidence))
            return restore(reference, horizon, rules, evidence=evidence)

        def archive_bank(rules, allowed):
            return () if rules[0][0][1] == MODE else bank(rules, allowed)

        def approve(native, checked, reference, cap, proposal, floor, score, seed, minimum=None, *, reset):
            _, mode, *details = proposal[2][0][0]
            arguments = native, checked, reference, cap, proposal, floor, score, seed, minimum
            if mode != MODE:
                ticket, receipt = authorize(*arguments, reset=reset)
                if ticket:
                    archive.pop(native, None)
                return ticket, receipt
            repeats = previous.scheduler.PLANNED_PRESSURE_REPEATS
            with patch.object(entry.admission, 'RESET_REPEATS', repeats):
                ticket, receipt = authorize(*arguments, reset=reset)
            if ticket:
                archive[native] = details[0]
            return ticket, dict(receipt, terminal_repeats=repeats)

        def check(receipt, capability, floor, cap, seed):
            repeats = receipt.get('terminal_repeats')
            if repeats is None:
                return verify(receipt, capability, floor, cap, seed)
            if repeats != previous.scheduler.PLANNED_PRESSURE_REPEATS:
                raise ValueError('terminal policies require the sealed repeated pressure schedule')
            with patch.object(entry.admission, 'RESET_REPEATS', repeats):
                return verify(receipt, capability, floor, cap, seed)

        def verify_transitions(receipt, capability, floor, cap, seed):
            original_verify(receipt, capability, floor, cap, seed)
            verify_attempts(receipt, floor, cap, seed)

        with (patch.object(previous.scheduler, 'graph_build', graph),
              patch.object(credit, 'restore', restore_mode), patch.object(base.transition, 'bank', archive_bank),
              patch.object(base.transition, 'verify_attempts', verify_transitions),
              patch.multiple(entry, short_admission=approve, verify_admission=check)):
            yield

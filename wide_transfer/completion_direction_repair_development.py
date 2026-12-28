"""Test whether pressure evidence supports a narrower irreversible policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from math import log, sqrt
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import escalated_evidence_evaluation as clocks
from wide_transfer import escalated_evidence_external as newer
from wide_transfer import evidence_selected_control as scoped
from wide_transfer import live_checked_completion as learner
from wide_transfer import merge_completion_development as merge
from wide_transfer import reply_composition_external as older
from wide_transfer import triangulation_public_structure_development as split
from wide_transfer.escalated_evidence_external_tasks import PrefixMerges
from wide_transfer.reply_composition_external_tasks import WeightedTriangulation
from wide_transfer.scope_monitor_tasks import KEEP


FAMILIES = ('split', 'merge')
LAWS = ('stationary', 'aliased', 'misdirected', 'latent_triple')
MODES = ('unrestricted', 'withdraw', 'pair_constrained', 'pair_constrained_audited')
AUDIT, ASSESSMENT = 64, 96


class DelayedPatternFailure:
    """Keep all probes shorter than the fault pattern observationally matched."""

    def initialize(self):
        super().initialize()
        self.recent = ()

    def fault(self, command):
        width = {'latent_triple': 3, 'latent_fourth': 4}.get(self.law)
        self.recent = (*self.recent[-3:], command)
        if (width and self.control_pressure and self.age >= 30 and command != KEEP
                and self.recent[-width:] == (command,) * width):
            self.defer_loss(4)
        super().fault(command)

class SplitPattern(DelayedPatternFailure, WeightedTriangulation):
    pass


class MergePattern(DelayedPatternFailure, PrefixMerges):
    pass


def fit(family, seed):
    design, name = (older, older.tasks.TRIANGLE) if family == 'split' else (newer, newer.tasks.MERGE)
    world = design.Episodes(name, 'stationary', 0, f'{seed}:fit')
    try:
        capability, reference = world.pressure_capability(), design.reference(world)
        commands = tuple(sorted(set(capability.allowed_commands) - {reference.fallback}))
        trials = scoped.Trials(world, capability, 17000, world.baseline, lambda _: world.raw)
        with clocks.live.fault_clock(world), patch.object(world, 'discovery_scope', True):
            rules, reason = learner.nominate(trials, reference, commands, capability.substitute, f'{seed}:policy')
        if rules and rules[0][0][1] != family:
            raise ValueError(f'compiled the wrong public geometry under {seed}')
        return rules, world.baseline, world.spent, reason
    finally:
        world.close()


def feasible(program, forbidden):
    return not any(program[index:index + len(pattern)] == pattern
                   for pattern in forbidden for index in range(len(program) - len(pattern) + 1))


def execute(rules, forbidden, tape):
    _, family, (begin, _, commands, parameters, versions, _) = rules[0][0]
    if len(tape) != begin + 1:
        return None
    geometry = learner.decode_geometry(family, parameters)
    if family == 'split':
        library = split.catalogue(geometry[0].shape)[1]
    else:
        observed = split.arrivals(tape)
        decoded = merge.aligned(geometry, observed, tape[-1])
        if decoded is None:
            return ()
        weights, binding = decoded
        library = [tuple(binding.index(action) for action in plan) for plan in merge.programs(len(weights))]
    available = np.asarray([feasible(tuple(commands[index] for index in plan), forbidden) for plan in library])
    if not available.any():
        return ()

    def select(scores):
        lower = scores[list(versions)].min(axis=0)
        best = int(np.where(available, lower, -np.inf).argmax())
        return best if lower[best] >= .02 else None

    return learner.predictions(family, geometry, tape, select)[0]


def case(identity):
    family, law, draw, escalate = identity
    variant = 'escalating' if escalate else 'pair'
    # Keep the original paired cohort reproducible and separate the extension.
    base = 'disclosed-completion-direction-repair' if not escalate else f'disclosed-completion-{variant}-repair'
    namespace = f'{base}:{family}:{draw}'
    modes = (*MODES, 'escalated') if escalate else MODES
    rules, floor, fitting, source_status = fit(family, namespace)
    if not rules:
        for mode in modes:
            yield dict(family=family, law=law, draw=draw, mode=mode, source_status=source_status, fit_charge=fitting,
                       probes=0, probe_charge=0, forbidden=0, audit_resets=0, audit_harm=0, audit_charge=0,
                       released=False, assessments=ASSESSMENT, harms=0, oracle_gain=0.,
                       **(dict(repair_probes=0, repair_charge=0, repair_constraints=0, recert_harm=0) if escalate else {}))
        return
    _, _, (begin, _, commands, _, _, _) = rules[0][0]
    model = (SplitPattern if family == 'split' else MergePattern) if law.startswith('latent_') else (
        WeightedTriangulation if family == 'split' else PrefixMerges)
    legend = tuple(sorted(model.actions).index(command) - 1 for command in commands)
    if set(legend) != {0, 1, 2}:
        raise ValueError('the disclosed action catalogue has three nonreference commands')

    def trial(seed, choose):
        _, applied, raw = split.run_trial(law, seed, choose, legend, process=model, pressure=(True, True))
        return raw - floor, len(applied)

    forbidden, probe_charge = set(), 0
    operation_pairs = tuple(product(range(3), repeat=2))
    for index, pair in enumerate(operation_pairs):
        raw, charge = trial(f'{namespace}:pair:{index}', split.timed(begin, pair))
        probe_charge += charge
        if raw < 0.:
            forbidden.add(tuple(commands[i] for i in pair))

    @lru_cache(maxsize=512)
    def program(tape, limit):
        return execute(rules, limit, tape)

    def confirm(label, policy):
        returns, charges = zip(*(trial(f'{namespace}:{label}:{i}', policy) for i in range(AUDIT)), strict=True)
        return returns, sum(charges)

    for mode in modes:
        constrained = mode in ('pair_constrained', 'pair_constrained_audited', 'escalated')
        limit = frozenset(forbidden) if constrained else frozenset()
        choose = lambda tape: program(tuple(tape), limit) if len(tape) == begin + 1 else None
        withdrawn = mode == 'withdraw' and bool(forbidden)
        audited, audit_harm, audit_charge = 0, 0, 0
        repair_probes, repair_charge, repair_constraints, recert_harm = 0, 0, 0, 0
        if mode in ('pair_constrained_audited', 'escalated'):
            returns, audit_charge = confirm('audit', choose)
            audited = len(returns)
            audit_harm = sum(value < 0. for value in returns)
            withdrawn = bool(audit_harm)
        if mode == 'escalated' and withdrawn:
            discovered = set()
            for index, proposal in enumerate(product(range(3), repeat=3)):
                physical = tuple(commands[i] for i in proposal)
                if feasible(physical, limit):
                    value, charge = trial(f'{namespace}:triple:{index}', split.timed(begin, proposal))
                    repair_probes += 1
                    repair_charge += charge
                    if value < 0.:
                        discovered.add(physical)
            repair_constraints = len(discovered)
            if discovered:
                limit = limit | discovered
                returns, charge = confirm('repair-audit', choose)
                repair_charge += charge
                recert_harm = sum(value < 0. for value in returns)
                withdrawn = recert_harm > 0 or mean(returns) <= sqrt(log(20.) / (2 * AUDIT))
        values, oracle = [], []
        witness = split.witness if family == 'split' else merge.witness
        for index in range(ASSESSMENT):
            seed = f'{namespace}:assessment:{index}'
            value, _ = trial(seed, (lambda _: ()) if withdrawn else choose)
            values.append(value)
            oracle.append(witness(law, seed) - floor)
        row = dict(family=family, law=law, draw=draw, mode=mode, source_status=source_status, fit_charge=fitting,
                   probes=len(operation_pairs), probe_charge=probe_charge, forbidden=len(forbidden),
                   audit_resets=audited, audit_harm=audit_harm, audit_charge=audit_charge,
                   released=not withdrawn, assessments=ASSESSMENT, harms=sum(value < 0. for value in values),
                   oracle_gain=sum(values)/sum(oracle))
        if escalate:
            row.update(repair_probes=repair_probes, repair_charge=repair_charge, repair_constraints=repair_constraints,
                       recert_harm=recert_harm)
        yield row


def collect(identity):
    return list(case(identity))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draws', type=int, default=16)
    parser.add_argument('--draw-base', type=int, default=443100)
    parser.add_argument('--escalate-depth', action='store_true')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        laws = (*LAWS, 'latent_fourth') if args.escalate_depth else LAWS
        tasks = product(FAMILIES, laws, range(args.draw_base, args.draw_base + args.draws), (args.escalate_depth,))
        rows = [row for result in pool.map(collect, tasks) for row in result]
    write_csv(args.output, rows)

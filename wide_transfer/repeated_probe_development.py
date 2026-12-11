"""Compare fitting a repeated response from single and repeated protected interventions."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import history_repair_panel as design
from wide_transfer.context_balanced_probes import (
    DISCOVERY_RESETS, ROUNDS, Assignment, Probe, cue_feature, discover_history, learned_rules,
    protected_trial, sample,
)
from wide_transfer.decision_history import METHODS, history_role, probe_actions
from wide_transfer.disagreement_event_development import audit_policy
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import compile_program
from wide_transfer.feedback_composition import cutoff
from wide_transfer.history_qualification import history_scope
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.repeated_response import RepeatedResponsePolicy
from wide_transfer.repeated_response_development import ASSESSMENTS, assess, cases
from wide_transfer.transport_learner import CheckedTrials


class RepeatingProbe(Probe):
    def __init__(self, base, horizon, start, cue, draw, tokens):
        super().__init__(base, horizon, start, cue, draw)
        self.tokens = tokens
        self.repetitions = 0

    def action(self, context, remaining, abort=False):
        if (not abort and self.command is not None and context.observation == self.cue
                and self.available(context)
                and cue_feature(context.history, self.tokens) == cue_feature(self.history, self.tokens)):
            self.repetitions += 1
            return self.command
        return super().action(context, remaining, abort)


def repeat_samples(world, base, start, cues, signals, seed, limit):
    checked, horizon = CheckedTrials(world), world.interface.horizon
    floor = world.interface.fixed_retreat
    assignment = Assignment(cues, probe_actions(world.interface), signals, seed, True)
    records, counts = defaultdict(list), Counter()
    repeated = losses = 0
    for cue, assigned, fold in assignment.schedule(ROUNDS):
        draw = partial(assignment.draw, cue, assigned, fold)
        probe = RepeatingProbe(base, horizon, start, cue, draw, signals[cue])
        protected_trial(checked, DeadlineController(probe), floor, limit)
        counts[cue] += 1
        if probe.history is not None:
            records[cue].append((probe.history, probe.command, world.raw, fold))
        repeated += bool(probe.repetitions)
        losses += world.raw < floor
    return records, counts, repeated, losses


def run(row):
    family, law, draw = (row[key] for key in ('family', 'regime', 'draw'))
    ledger = row['arms'][METHODS[-1]]
    repair, clock = ledger['repair'], row['clocks'][-1]
    if not (repair and repair['approved'] and row['switch'] <= repair['start'] <= repair['finish'] <= clock
            and live_at(ledger['timeline'], clock) == live_at(ledger['timeline'], repair['finish'])):
        return []
    parent = tuples(repair['parent'])
    seed = f'repeated-probe-development:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    world = design.Episodes(family, law, 0, f'discover:{seed}')
    try:
        horizon, floor = world.interface.horizon, world.baseline
        reference = DeadlineController(design.reference(world))
        base = compile_program(reference, parent, horizon) if parent is not None else reference
        start = cutoff(parent) if parent else 0
        cues, signals, _, _ = discover_history(world, base, start, lambda _: world.raw,
                                                DISCOVERY_RESETS * (horizon + 1))
        discovery_charge = world.spent
    finally:
        world.close()
    result = []
    scope = partial(history_scope, role_key=history_role)
    for repeated in (False, True):
        world = design.Episodes(family, law, 0, f'fit:{seed}')
        try:
            limit = ROUNDS * len(cues) * len(probe_actions(world.interface)) * (horizon + 1)
            if repeated:
                records, counts, repeat_trials, losses = repeat_samples(world, base, start, cues, signals, seed, limit)
            else:
                records, counts, receipts = sample(world, base, start, cues, signals, seed, lambda _: world.raw,
                                                   limit, stratified=True)
                repeat_trials, losses = 0, sum(trial[-1] < floor for *_, trial in receipts)
            if world.blocked:
                raise ValueError('the protected fit used a command outside the catalogue')
            rules, fitted = learned_rules(records, counts, signals, floor)
            fit_charge = discovery_charge + world.spent
        finally:
            world.close()
        candidate = DeadlineController(RepeatedResponsePolicy(base, horizon, start, rules))
        proposal_gain, proposal_losses, _ = assess(family, law, f'assess:{seed}', candidate, False, width)
        world = design.Episodes(family, law, 0, f'audit:{seed}')
        try:
            guarded, approved, _, audit_charge, audit_losses = audit_policy(world, reference, candidate, seed, scope)
        finally:
            world.close()
        released_gain, raw_losses, three = assess(family, law, f'assess:{seed}', guarded, True, width)
        result.append(dict(family=family, law=law, draw=draw, repeat_training=repeated, fitted=fitted,
                           discovery_and_fit=fit_charge, training_trials=sum(counts.values()),
                           repeated_trials=repeat_trials, fit_losses=losses, audit_charge=audit_charge,
                           audit_losses=audit_losses, approved=approved, proposal_gain=proposal_gain,
                           proposal_losses=proposal_losses, released_gain=released_gain if approved else 0.,
                           released_losses=raw_losses if approved else 0, three_executed=three if approved else 0))
    if result[0]['training_trials'] != result[1]['training_trials']:
        raise ValueError('the compared fits require the same planned reset count')
    return result


def report(source, output, cohort):
    with ProcessPoolExecutor(max_workers=2) as pool:
        draws = [row for bundle in pool.map(run, cases(source, cohort), chunksize=1) for row in bundle]
    groups = defaultdict(list)
    for row in draws:
        groups[row['family'], row['law'], row['repeat_training']].append(row)
    cells = []
    for (family, law, repeated), rows in sorted(groups.items()):
        totals = {key: sum(row[key] for row in rows) for key in
                  ('approved', 'training_trials', 'repeated_trials', 'fit_losses', 'audit_losses', 'released_losses', 'three_executed')}
        averages = {key: mean(row[key] for row in rows) for key in
                    ('discovery_and_fit', 'audit_charge', 'proposal_gain', 'released_gain')}
        cells.append(dict(family=family, law=law, repeat_training=repeated, draws=len(rows),
                          exposures=ASSESSMENTS * totals['approved'], **totals, **averages))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'draws.csv', draws)
    write_csv(output / 'cells.csv', cells)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--cohort', type=int, default=37)
    report(**vars(parser.parse_args()))

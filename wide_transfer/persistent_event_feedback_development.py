"""Compare retained public events with matched current-reading feedback."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
from statistics import mean
from sys import modules
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from online_study.__main__ import compressed_records
from wide_transfer import persistent_event_feedback as events
from wide_transfer import recurrent_archive_transfer_panel as transfer
from wide_transfer import recurrent_context_transfer_evaluation as context
from wide_transfer import recurrent_context_transfer_panel as recall
from wide_transfer import recurrent_context_transfer_study as checks
from wide_transfer import recurrent_randomized_service as initial
from wide_transfer import recurrent_screen_study as shared
from wide_transfer.history_repair_study import tuples
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.panel import REGIMES
from wide_transfer.protected_prefix_study import roster
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.verify import ROOT


ARMS = 'initial_history', 'pooled_reading', 'retained_events'
NAMESPACE = 'protected-event-feedback-development'
MEMORY_FAMILY, REFUSAL = transfer.MEMORY_FAMILY, transfer.REFUSAL
FAMILIES = {MEMORY_FAMILY: transfer, 'ion_diffusion': transfer, recall.MEMORY_FAMILY: recall, REFUSAL: transfer}
SHARDS = {family: 32 if family != REFUSAL else 8 for family in FAMILIES}
DRAWS, ENGINEERING = tuple(range(1877400, 1878424)), 1878999
LATE, EARLY = context.PHASES, context.EARLY_CLOCK
PHASES = (*LATE, EARLY)
TARGET_LAWS = ('stationary', 'objective')
LIFT, PRESERVATION, RECERTIFIED = .10, -.025, .50
LIFT_TAIL = .005 / (len(TARGET_LAWS) * len(LATE) * len(ARMS[:-1]))
PRESERVATION_TAIL = .005 / ((len(FAMILIES)-2) * len(REGIMES) * len(LATE))
RECERTIFICATION_TAIL = .005 / len(LATE)
EARLY_TAIL = .005 / (8 * len(ARMS) * (len(FAMILIES)-1) * len(context.LAWS))
LOCK = ROOT / 'wide_transfer' / 'persistent-event-feedback-development-lock.json'
SOURCES = ('.github/workflows/wide-transfer-persistent-event-feedback.yml',
           'WIDE_TRANSFER_PERSISTENT_EVENT_FEEDBACK_DEVELOPMENT.md', 'wide_transfer/persistent_event_feedback.py',
           'wide_transfer/persistent_event_feedback_development.py',
           'wide_transfer/recurrent-context-transfer-panel-lock.json',
           'wide_transfer/recurrent-archive-transfer-panel-lock.json')
COUNTS = ('event_active', 'event_released', 'event_recertified', 'event_repaired_active', 'event_group_fits', 'event_probes',
          'event_candidate_keys', 'event_visited_keys', 'event_supported_probes', 'event_positive_probes',
          'event_raw_losses', 'event_fit_charge',
          'event_pressure_rejections')


def matched_probes(build):
    """Keep a receipt for the fitting evidence common to both projections."""
    project = events.project_effects

    def proposal(*args):
        fingerprint = None
        supported, visited = 0, 0

        def fingerprinted(probes, visits, actions):
            nonlocal fingerprint, supported, visited
            # The estimator also evaluates assignments for unreached keys. Save the actual visits first.
            recorded = [(row.assignment.seed, row.group, row.raw, sorted(row.assignment.choices.items(),
                         key=lambda item: events.stable_key(item[0]))) for row in probes]
            supported = sum(bool(reached) for _, _, _, reached in recorded)
            visited = len({key for _, _, _, reached in recorded for key, _ in reached})
            signature = actions, list(visits.items()), recorded
            fingerprint = sha256(json.dumps(signature, separators=(',', ':')).encode()).hexdigest()
            return project(probes, visits, actions)

        with patch.object(events, 'project_effects', fingerprinted):
            choices, status, receipt = build(*args)
        return choices, status, dict(receipt, event_fit_sha256=fingerprint, event_supported_probes=supported,
                                    event_visited_keys=visited)

    return proposal


def event_arm(contextual):
    build, control = events.make_builder(contextual=contextual, timing_tolerance=1, reference_anchor=True,
                                         incumbent_context=True)
    return matched_probes(build), control


_pooled, _ = event_arm(False)
_retained, control = event_arm(True)
BUILDERS = dict(zip(ARMS, (initial.build, _pooled, _retained), strict=True))


def event_policy(rules):
    return bool(rules and rules[0][0][0] == events.TAG)


def event_scope(ledger, moment, switch):
    attempts = [entry for entry in ledger['receipt']['attempts'] if entry['finish'] <= moment]
    released = [entry for entry in attempts if entry['approved'] and event_policy(entry['rules'])]
    fitted = [attempt['fitted'] for attempt in attempts]
    live = live_at(ledger['timeline'], moment)
    active = live is not None and event_policy(live[1])
    return dict(event_active=active, event_released=len(released),
                event_recertified=sum(entry['start'] >= switch for entry in released),
                event_repaired_active=active and released[-1]['start'] >= switch,
                event_group_fits=sum(bool(entry.get('event_groups')) for entry in fitted),
                event_candidate_keys=sum(entry.get('event_history_keys', 0) for entry in fitted),
                **{key: sum(entry.get(key, 0) for entry in fitted) for key in ('event_probes', 'event_supported_probes',
                                                                            'event_positive_probes', 'event_raw_losses',
                                                                            'event_visited_keys')},
                event_fit_charge=sum(entry.get('event_anchor_charge', 0)+entry.get('event_probe_charge', 0)
                                     for entry in fitted),
                event_pressure_rejections=sum(entry.get('event_pressure_rejected', False) for entry in fitted))


def regimes(family):
    return FAMILIES[family].regimes(family)


def construct(family, law, switch, seed):
    return FAMILIES[family].Episodes(family, law, switch, seed)


def ceiling(family, law):
    return FAMILIES[family].ceiling(family, law)


def enforced_floor(family, law):
    return FAMILIES[family].enforced_floor(family, law)


def reference(world):
    return FAMILIES[world.family].reference(world)


def witness(world, law):
    return FAMILIES[world.family].witness(world, law)


class Evaluation(context.Evaluation):
    def case(self, family, law, draw):
        with patch.multiple(context, ARMS=ARMS, BUILDERS=BUILDERS, control=control):
            row = super().case(family, law, draw)
        if self.families[family].qualified:
            clocks = zip(PHASES, (*row['clocks'], row['early_clock']), strict=True)
            for phase, moment in clocks:
                for ledger in row['arms'].values():
                    ledger['scores'][phase].update(event_scope(ledger, moment, row['switch']))
        return row

    def aggregate(self, family, law, rows):
        with patch.multiple(context, ARMS=ARMS, EARLY_TAIL=EARLY_TAIL):
            cells = super().aggregate(family, law, rows)
        for cell in cells:
            if not cell['qualified']:
                continue
            arm, phase = cell['arm'], cell['phase']
            scores = [row['arms'][arm]['scores'][phase] for row in rows]
            cell.update({key: sum(score[key] for score in scores) for key in COUNTS})
            active = [score for score in scores if score['active']]
            floor = self.enforced_floor(family, law)
            width = self.ceiling(family, law)-floor
            cell['conditional_raw_gain_fraction'] = ((mean(score['guarded']['value'] for score in active)-floor)/width
                                                     if active else None)
            if arm != ARMS[-1] or law not in REGIMES:
                continue
            offers = [score['offered_value'] for score in scores]
            for comparator in ARMS[:-1]:
                paired = [value-row['arms'][comparator]['scores'][phase]['offered_value']
                          for value, row in zip(offers, rows, strict=True)]
                cell[f'gain_lift_{comparator}'] = mean(paired)/width
                if phase in LATE and family == MEMORY_FAMILY and law in TARGET_LAWS:
                    cell[f'gain_lift_{comparator}_lower'] = paired_lower(paired, LIFT_TAIL)/width
                elif phase in LATE and family != MEMORY_FAMILY and comparator == ARMS[0]:
                    cell[f'gain_lift_{comparator}_lower'] = paired_lower(paired, PRESERVATION_TAIL)/width
            if (family, law) == (MEMORY_FAMILY, 'objective') and phase in LATE:
                cell['event_repaired_active_lower'] = lower_event(cell['event_repaired_active'], len(rows),
                                                                  RECERTIFICATION_TAIL)
        return cells


PANEL = Evaluation(NAMESPACE, {family: source.FAMILIES[family] for family, source in FAMILIES.items()},
                   regimes, construct, reference, witness, enforced_floor, transfer.raw_return,
                   ceiling, nominations={MEMORY_FAMILY: 'objective', 'ion_diffusion': 'dynamics',
                                         recall.MEMORY_FAMILY: 'actions'})


def validate(row, identity):
    with patch.object(checks, 'ARMS', ARMS):
        checks.validate(PANEL, row, identity)
    if not PANEL.families[identity[0]].qualified:
        return
    for arm, ledger in row['arms'].items():
        for attempt in ledger['receipt']['attempts']:
            source = attempt['fitted']
            groups = source.get('event_groups', ())
            outcomes = source.get('event_probes', 0)
            digest = source.get('event_fit_sha256')
            costs = sum(source.get(key, 0) for key in ('event_anchor_charge', 'event_probe_charge', 'event_selection_charge'))
            rules = attempt['rules']
            scored = sum(source.get(key, 0) for key in ('event_positive_probes', 'event_raw_losses'))
            if (costs > source['fit_charge'] or outcomes < max(scored, source.get('event_supported_probes', 0))
                    or source.get('event_visited_keys', 0) > source.get('event_history_keys', 0)
                    or outcomes and not (digest and groups)):
                raise ValueError('every event probe requires charged evidence in a supported memory hypothesis')
            if arm == ARMS[0] and (digest or event_policy(rules)):
                raise ValueError('the initial history control must preserve its original fitting procedure')
            if event_policy(rules) and (tuples(rules[0][0][1]) != tuples(groups) or not digest
                    or outcomes < events.MIN_FIT_RESETS or source['event_pressure_rejected']
                    or not source['event_selection_charge']):
                raise ValueError('an event controller needs randomized fitting and independent complete selection')
        for phase, moment in zip(PHASES, (*row['clocks'], row['early_clock']), strict=True):
            expected = event_scope(ledger, moment, row['switch'])
            if any(ledger['scores'][phase][key] != value for key, value in expected.items()):
                raise ValueError('memory and repair measurements must reproduce from the chronological record')
    first_fits = [row['arms'][arm]['receipt']['attempts'][0]['fitted'] for arm in ARMS[1:]]
    same_evidence = ('global_charge', 'event_fit_sha256', 'event_groups', 'event_probe_charge', 'event_probes',
                     'event_supported_probes', 'event_history_keys', 'event_visited_keys', 'event_anchor_charge',
                     'event_incumbent_context')
    if any(first_fits[0][key] != first_fits[1][key] for key in same_evidence):
        raise ValueError('both event projections must start with the same charged fitting evidence')


def verdict(cells, memory_family):
    active = {(cell['family'], cell['regime'], cell['phase']): cell for cell in cells
              if cell['qualified'] and cell['arm'] == ARMS[-1]}
    primary = [(memory_family, law, phase) for law, phase in product(TARGET_LAWS, LATE)]
    mechanism_misses = [item for item in primary if not (active[item]['event_active'] and active[item]['oracle_80']
                        and all(active[item][f'gain_lift_{arm}_lower'] >= LIFT for arm in ARMS[:-1]))]
    preservation_misses = [item for item, cell in active.items() if item[0] != memory_family and item[1] in REGIMES
                           and item[2] in LATE and cell[f'gain_lift_{ARMS[0]}_lower'] < PRESERVATION]
    harm_misses = [item for item, cell in active.items() if item[2] in LATE and (
                  not cell['unconditional_pass'] or item[1] in REGIMES and not cell['risk_pass'])]
    recertification_misses = [phase for phase in LATE if
                              active[memory_family, 'objective', phase]['event_repaired_active_lower'] < RECERTIFIED]
    stationary_misses = [family for family in PANEL.families if PANEL.families[family].qualified
                         and active[family, 'stationary', 'final']['false_alarm_upper'] > .05]
    refusal_misses = [cell['regime'] for cell in cells if not cell['qualified'] and not cell['control_pass']]
    joint = {phase: {str(target): sum(cell[f'oracle_{target}'] and cell['risk_pass']
                                    for (_, law, clock), cell in active.items() if law in REGIMES and clock == phase)
                     for target in (80, 90)} for phase in PHASES}
    passed = not any((mechanism_misses, preservation_misses, harm_misses, stationary_misses, refusal_misses,
                      recertification_misses))
    return dict(passed=passed,
                primary=primary, mechanism_misses=mechanism_misses, preservation_misses=preservation_misses,
                harm_misses=harm_misses, stationary_misses=stationary_misses, refusal_misses=refusal_misses,
                recertification_misses=recertification_misses, joint_attainment=joint)


def manifest():
    return dict(archive=transfer.lock(), recall=recall.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the registered event-feedback development comparison changed')
    return file_hash(LOCK)


def matrix(_design=None):
    lock()
    return dict(include=[dict(family=family, shard=shard) for shard in range(max(SHARDS.values()))
                         for family in SHARDS if shard < SHARDS[family]])


def evaluate(identity):
    row = PANEL.case(*identity)
    validate(row, identity)
    return row


def generate(design, family, shard, output, engineering, workers):
    signature = lock()
    identities = tuple(roster(design, family, shard, engineering=engineering))
    output.mkdir(parents=True, exist_ok=True)
    path = output/f'{family}-{shard}.jsonl.gz'
    with ProcessPoolExecutor(max_workers=workers) as pool, compressed_records(path) as emit:
        for row in pool.map(evaluate, identities, chunksize=1):
            emit(row)
    write_json(path.with_suffix('.json'), dict(lock=signature, sha256=file_hash(path), rows=len(identities)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    operations = parser.add_subparsers(dest='operation', required=True)
    operations.add_parser('matrix')
    runner = operations.add_parser('generate')
    runner.add_argument('--family', choices=SHARDS, required=True)
    runner.add_argument('--shard', type=int, required=True)
    runner.add_argument('--output', type=Path, required=True)
    runner.add_argument('--engineering', action='store_true')
    runner.add_argument('--workers', type=int, default=2)
    family_report = operations.add_parser('family-report')
    family_report.add_argument('--family', choices=SHARDS, required=True)
    for command in (family_report, operations.add_parser('assemble')):
        command.add_argument('--source', type=Path, required=True)
        command.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    design = modules[__name__]
    if args.operation == 'matrix':
        print(json.dumps(matrix()))
    elif args.operation == 'generate':
        generate(design, args.family, args.shard, args.output, args.engineering, args.workers)
    elif args.operation == 'family-report':
        shared.family_report(design, args.family, args.source, args.output)
    else:
        with patch.multiple(checks, DRAWS=DRAWS, ARMS=ARMS, matrix=matrix, verdict=verdict):
            checks.assemble(design, args.source, args.output)


if __name__ == '__main__':
    main()

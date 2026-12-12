"""Summarize the registered local-recourse cohort and replay approved repairs."""

import argparse
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import local_repeat_panel as panel
from wide_transfer.core import episode
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.local_repeat_guard import guarded_policy, recourse_used
from wide_transfer.local_repeat_repair import ARMS
from wide_transfer.local_repeat_study import matrix, normalized_program
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.scope_monitor_evaluation import MISDIRECTED
from wide_transfer.transport_learner import CheckedTrials

def summarize(source, report):
    roster = {(family, law, draw) for family in panel.FAMILIES for law, draw in product(panel.regimes(family), panel.DRAWS)}
    groups = defaultdict(Counter)
    gaps = defaultdict(lambda: ([], [], [], [], []))
    programs = defaultdict(Counter)
    seal = panel.lock()
    expected = {f"{job['family']}-{job['shard']}.jsonl.gz" for job in matrix(panel)['include']}
    paths = sorted(source.rglob('*.jsonl.gz'))
    if len(paths) != len(expected) or {path.name for path in paths} != expected:
        raise ValueError('recourse diagnostics require all original qualification shards')
    for path in paths:
        _, outcomes = verified_shard(path, seal)
        for row in outcomes:
            family, law, draw = (row[k] for k in ('family', 'regime', 'draw'))
            roster.remove((family, law, draw))
            if not panel.FAMILIES[family].qualified:
                continue
            finish = row['clocks'][-1]
            witness, reference = row['witness']['value'], row['baseline']['value']
            for arm in ARMS:
                result = row['arms'][arm]
                key = family, law, arm
                lease = live_at(result['timeline'], finish)
                stats = groups[key]
                stats['draws'] += 1
                stats['live'] += lease is not None
                stats['recourse_live'] += lease is not None and lease[0][1] is not None
                stats['recourse_ever_fresh'] += result['scores']['final']['guarded']['recourse'] > 0.
                active = result['scores']['final']['guarded']['value']
                pieces = (row['ceiling'] - reference, row['ceiling'] - witness,
                          (1. - OPERATIONAL) * (witness - reference),
                          OPERATIONAL * (witness - reference) if lease is None else 0.,
                          OPERATIONAL * (witness - active) if lease is not None else 0.)
                for component, value in zip(gaps[key], pieces, strict=True):
                    component.append(value)
                repair = result['repair']
                done = bool(repair and row['switch'] <= repair['start'] <= repair['finish'] <= finish)
                stats['repairs'] += done
                if not done:
                    continue
                stats['tested'] += repair['recourse'] is not None
                stats['selected'] += repair['candidate'] is not None and repair['candidate'][1] is not None
                stats['approved'] += repair['approved']
                stats['local_approved'] += repair['approved'] and repair['candidate'][1] is not None
                if law == MISDIRECTED and repair['approved']:
                    program, scope = live_at(result['timeline'], repair['finish'])
                    programs[key][(normalized_program(program), tuple((a, b, tuple(c)) for a, b, c in scope))] += 1
    if roster:
        raise ValueError('the recourse cohort did not match its original registry')

    stages, gap_results = [], []
    for (family, law, arm), values in sorted(groups.items()):
        stages.append(dict(family=family, regime=law, arm=arm, **values))
        oracle, outside, role, absence, quality = map(mean, gaps[family, law, arm])
        gap_results.append(dict(family=family, regime=law, arm=arm, witness_gap=outside/oracle, role_gap=role/oracle,
                                availability_gap=absence/oracle, quality_gap=quality/oracle))
    report.mkdir(parents=True, exist_ok=True)
    write_csv(report / 'stages.csv', stages)
    write_csv(report / 'gain-gap.csv', gap_results)

    strata = tuple(product((False, True), repeat=2))
    measured = {}
    rows = []
    for (family, law, arm), policies in sorted(programs.items()):
        total = sum(policies.values())
        rates, interventions = [], []
        for pressure in strata:
            harm_weight, recourse_weight = 0, 0
            for lease, count in policies.items():
                key = family, pressure, lease
                if key not in measured:
                    harmful, intervened = 0, 0
                    for index in range(64):
                        native = panel.Episodes(family, law, 0, f'local-repeat-forced:{family}:{index}')
                        native.forced = pressure
                        try:
                            reference = DeadlineController(panel.reference(native))
                            policy = guarded_policy(reference, lease, native.interface.horizon)
                            trial = episode(CheckedTrials(EvidenceEpisodes(native,native.read_before_action)),
                                            native.interface.horizon + 1, policy)
                            if native.blocked or trial.returned < native.baseline:
                                raise ValueError('a forced recourse comparison violated the protection interface')
                            harmful += native.raw < native.baseline
                            intervened += recourse_used(policy, trial)
                        finally:
                            native.close()
                    measured[key] = harmful / 64, intervened / 64
                risk, activated = measured[key]
                harm_weight += count * risk
                recourse_weight += count * activated
            rates.append(harm_weight / total)
            interventions.append(recourse_weight / total)
        rows.append(dict(family=family, regime=law, arm=arm, approved=total, distinct=len(policies),
                         neither=rates[0], repair_fault=rates[1], control_fault=rates[2], both_faults=rates[3],
                         repair_fault_recourse=interventions[1]))
    if rows:
        write_csv(report / 'fault-strata.csv', rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    summarize(arguments.source, arguments.output)

"""Attribute admitted gain to availability, operating share and controller value."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import recurrent_context_transfer_panel as design
from wide_transfer import recurrent_context_transfer_study as study
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.recurrent_context_transfer_evaluation import ARMS, EARLY_CLOCK
from wide_transfer.recurrent_replication_evaluation import check_incumbent
from wide_transfer.recurrent_screen_diagnostics import contributions
from wide_transfer.triggered_audit_transfer import PHASES


def summarize(records, output, *, registry=design, arms=ARMS):
    counts, evidence = Counter(), defaultdict(Counter)
    identities = defaultdict(set)
    for row in records:
        family, law = row['family'], row['regime']
        if not registry.FAMILIES[family].qualified:
            raise ValueError('gain attribution requires the qualifying policies and positive reference headroom')
        in_group = identities[family, law]
        if row['draw'] in in_group:
            raise ValueError('an original draw must appear once')
        in_group.add(row['draw'])
        reference, ceiling = row['baseline']['value'], row['ceiling']
        width = ceiling-reference
        for arm in arms:
            ledger = row['arms'][arm]
            for phase, clock in zip((*PHASES, EARLY_CLOCK), (*row['clocks'], row['early_clock']), strict=True):
                key = family, law, arm, phase
                counts[key] += 1
                score = ledger['scores'][phase]
                operation, active = score['operation'], score['active']
                earned, candidate = score['offered_value']-reference, score['guarded']['value']-reference
                diagnostics = dict(memory_active=int(score['memory_active']), context_eligible=int(score['context_eligible']),
                                   context_charge=score['context_charge'], effective_operational_share=operation)
                if 'feedback_active' in score:
                    diagnostics.update(feedback_active=int(score['feedback_active']), feedback_charge=score['feedback_charge'],
                                       feedback_revisions=score['feedback_revisions'])
                if phase == EARLY_CLOCK:
                    diagnostics.update(available=int(active), offered_fraction=earned/width,
                                       unavailable_loss=int(not active), operation_loss=active*(1.-operation),
                                       controller_loss=operation*(width-candidate)/width, active_candidate_gain=active*candidate)
                else:
                    diagnostics.update(contributions(ledger, clock, phase, reference, ceiling))
                    if 'incumbent' in score:
                        incumbent = score['incumbent']
                        prior_value = incumbent['value']
                        diagnostics.update(prior_available=int(incumbent['available']), replacements=int(incumbent['replaced']),
                                           prior_offered_fraction=incumbent['operation']*(prior_value-reference)/width,
                                           active_advantage_over_incumbent=(candidate+reference-prior_value)/width
                                           if incumbent['available'] else 0.)
                evidence[key].update(diagnostics)
    eligible = {(family, law) for family, spec in registry.FAMILIES.items()
                if spec.qualified for law in registry.regimes(family)}
    if set(identities) != eligible or any(draws != set(registry.DRAWS) for draws in identities.values()):
        raise ValueError('the diagnostics require every original qualifying draw once')
    rows = [dict(family=family, law=law, arm=arm, phase=phase, draws=counts[family, law, arm, phase],
                 **{name: value/counts[family, law, arm, phase] for name, value in fields.items()})
            for (family, law, arm, phase), fields in sorted(evidence.items())]
    write_csv(output, rows)


def signed_records(source, *, registry=design, validator=study.validate):
    seal = registry.lock()
    roster = {f'{family}-{shard}.jsonl.gz': (family, shard) for family, spec in registry.FAMILIES.items()
              if spec.qualified for shard in range(registry.SHARDS[family])}
    paths = sorted(path for path in source.rglob('*.jsonl.gz') if path.name in roster)
    if len(paths) != len(roster) or {path.name for path in paths} != roster.keys():
        raise ValueError('the source directory must contain a single payload for every signed qualifying shard')
    for path in paths:
        family, shard = roster[path.name]
        _, records = verified_shard(path, seal)
        for identity, row in zip(study.roster(registry, family, shard), records, strict=True):
            validator(registry.PANEL, row, identity)
            if registry.NOMINATIONS[family] == identity[1]:
                check_incumbent(row)
            yield row


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    summarize(signed_records(args.source), args.output)

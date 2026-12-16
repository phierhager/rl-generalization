"""Describe recovery availability, protected payouts and realized substitutions."""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from online_split_audit import lower_mean
from wide_transfer import partial_transport_panel as design
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.partial_transport_evaluation import ARMS_REPAIR, CHECKPOINTS
from wide_transfer.study import ALPHA_GAIN, upper_binomial


def readings(root):
    lock = design.lock()
    grouped = defaultdict(dict)
    for shard in sorted(root.rglob('*.jsonl.gz')):
        _, rows = verified_shard(shard, lock)
        for row in rows:
            key = row['family'], row['regime']
            if row['draw'] in grouped[key]:
                raise ValueError('duplicated qualified diagnostic draw')
            grouped[key][row['draw']] = row
    if set(grouped) != {(family, law) for family in design.FAMILIES for law in design.regimes(family)}:
        raise ValueError('diagnostics require all original conditions')
    for key, rows in sorted(grouped.items()):
        if set(rows) != set(design.DRAWS):
            raise ValueError(f'incomplete registered diagnostics for {key}')
        yield key, [rows[draw] for draw in design.DRAWS]


def report(root, output):
    stages, pairs, witnesses = [], [], []
    tests = len(ARMS_REPAIR) * len(CHECKPOINTS)
    bound_tail = .02 / ((tests * 2 + 1) * design.PANEL.qualified)
    registered_tail = ALPHA_GAIN / (tests * 2 * 3 * design.PANEL.qualified)
    for (family, regime), rows in readings(root):
        spec = design.FAMILIES[family]
        if not spec.qualified:
            continue
        width = 1 - spec.baseline
        witness = mean(row['oracle'][0] for row in rows)
        feasible_gain = witness - spec.baseline
        normalized_witness = [(row['oracle'][0] - spec.baseline) / width for row in rows]
        feasible_lower = width * lower_mean(normalized_witness, bound_tail)
        witnesses.append(dict(family=family, regime=regime, draws=len(rows), value=witness,
                              registered_gain_lower=width * lower_mean(normalized_witness, registered_tail)))
        for check, arm in product(CHECKPOINTS, ARMS_REPAIR):
            choices = [row['arms'][arm] for row in rows]
            cases = [choice['assessment'][check] for choice in choices]
            live = [outcome for outcome in cases if outcome['policy'] is not None]
            normalized = (mean(outcome['value'] for outcome in cases) - spec.baseline) / width
            upper = upper_binomial(len(live), len(cases), bound_tail)
            bad_on_live = sum((choice['risky'] or choice['paid']['loss']) and case['policy'] is not None
                              for choice, case in zip(choices, cases, strict=True))
            stages.append(dict(family=family, regime=regime, arm=arm, checkpoint=check,
                               feasible_gain=feasible_gain, available_fraction=len(live)/len(cases),
                               availability_oracle_fraction_upper=(upper * width / feasible_lower if feasible_lower > 0 else None),
                               oracle_fraction_at_ceiling=normalized,
                               fraction_of_feasible_gain=(normalized*width/feasible_gain if feasible_gain > 0 else None),
                               conditional_live_oracle_fraction=(mean(x['value'] - spec.baseline for x in live) / width if live else None),
                               paid_or_risky_conditional_on_checkpoint_upper=upper_binomial(bad_on_live, len(live), bound_tail),
                               substitutions=mean(x['substitution'] for x in cases),
                               floor_consequence_observed=sum(x.get('floor_dependent', 0) for x in cases),
                               floor_consequence_measured=sum('floor_dependent' in x for x in live)))
        for check in CHECKPOINTS:
            use = defaultdict(list)
            same = 0
            for row in rows:
                prior, partial = (row['arms'][arm]['assessment'][check] for arm in ARMS_REPAIR)
                same += prior['policy'] == partial['policy']
                key = ('both' if prior['policy'] and partial['policy'] else 'whole_only' if prior['policy'] else
                       'partial_only' if partial['policy'] else 'neither')
                use[key].append((partial['value'] - prior['value']) / width)
            for selection in ('both', 'whole_only', 'partial_only', 'neither'):
                effects = use[selection]
                pairs.append(dict(family=family, regime=regime, checkpoint=check, active=selection, draws=len(effects),
                                  same_record_draws=same, gain_effect=mean(effects) if effects else None,
                                  contribution_to_paired_gain=sum(effects) / len(rows)))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / 'checkpoint-stages.csv', stages)
    write_csv(output / 'paired-change-attribution.csv', pairs)
    write_csv(output / 'witness.csv', witnesses)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    report(**vars(parser.parse_args()))

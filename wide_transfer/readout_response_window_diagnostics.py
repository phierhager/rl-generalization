"""Separate acquisition, sparse return evidence, and admission in signed draws."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer import acquired_readout_roles as roles
from wide_transfer import compact_readout_development as compact
from wide_transfer import ranking_feature_selection as comparison
from wide_transfer import readout_response_window_external_panel as design
from wide_transfer.readout_recovery_attribution import authenticated_rows


def sources(source, floor):
    count = len(source.get('roles', ()))
    completed = source['status'] == 'complete'
    fit = ()
    if completed:
        start = compact.REF+compact.SHARED+(count+1)*roles.ABLATION_RESETS
        fit = source['resets'][start:start+comparison.RETURN_TRIALS]
        if len(fit) != comparison.RETURN_TRIALS or any(not valid or raw < floor for raw, _, valid in fit):
            raise ValueError('completed compact fitting must have its complete protected return evidence')
    return dict(two_proposed_roles=count==2,
                complete_two_role_fit=completed and count==2,
                omission_gate_failed=source['status']=='role_ablation',
                one_role_unavailable=source['status']=='role_ablation' and count==2
                and tuple(sorted(source.get('active', ())))==(0, roles.ABLATION_RESETS),
                fit_episodes=len(fit), positive_fit_episodes=sum(raw>floor for raw, _, _ in fit))


def report(archives, receipts, output):
    groups = defaultdict(Counter)
    for row in authenticated_rows(archives, receipts, registration=design):
        family, law = row['family'], row['regime']
        for arm, ledger in row['arms'].items():
            result = groups[family, law, arm]
            result.update(draws=1)
            attempts = ledger['receipt']['attempts']
            initial = attempts[0]['fitted'].get('compact')
            if initial is not None:
                result.update(first_compact_fit=1)
                result.update({f'first_{key}':value for key,value in sources(initial, design.floor(family,law)).items()})
            completed = [sources(attempt['fitted']['compact'],design.floor(family, law)) for attempt in attempts
                         if 'compact' in attempt['fitted']]
            result.update(any_complete_two_role_fit=any(item['complete_two_role_fit'] for item in completed),
                          any_positive_fit_episode=any(item['positive_fit_episodes'] for item in completed),
                          any_approval=any(attempt['approved'] for attempt in attempts))
    measures = tuple(sorted({key for group in groups.values() for key in group}))
    rows = []
    for (family, law, arm), group in sorted(groups.items()):
        if group['draws'] != len(design.DRAWS):
            raise ValueError('a mechanism diagnostic must cover all frozen draws in the cell')
        rows.append(dict(family=family, law=law, arm=arm, **{key:group[key] for key in measures}))
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('--archives', '--receipts', '--output'):
        parser.add_argument(option, type=Path, required=True)
    report(**vars(parser.parse_args()))

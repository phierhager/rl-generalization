"""Replay authenticated ordinary monitoring trajectories as reusable role discovery evidence."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as verification
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer import postedit_candidate_supply_development as study
from wide_transfer.verified_native_routing_support import signature


service, core = study.service, study.core
spacing = core.boundary.spacing
BASE_MONITOR = spacing.monitor
STRIDE, BUDGETS = 49, (6, 12, 24)


def replay(row):
    identity = row['family'], row['law'], row['draw']
    captures = []

    def monitor(batch):
        base = BASE_MONITOR(batch)

        def factory(frame, interface):
            class Archived(base(frame, interface)):
                def pair_wrapper(self, pair):
                    existing = super().pair_wrapper(pair)

                    def capture(world, checked, reference, candidate, mode, order, score, floor):
                        result = existing(world, checked, reference, candidate, mode, order, score, floor)
                        trial, value, baseline, finished, receipts = result
                        if (mode == self.capability.catalogue.ordinary and trial is not None and baseline is not None
                                and len(receipts) == 2 and all(valid for _, valid in receipts) and value >= floor):
                            words, actions, _ = core.histories(((trial, value),))[0]
                            captures.append((world.spent, tuple(map(roles.collection.unwrap, words[:len(actions)]))))
                        return result

                    return capture

            return Archived

        return factory

    with (patch.object(spacing, 'monitor', monitor), patch.multiple(service, panel=study.source, NAMESPACE=study.NAMESPACE)):
        current, learned = service.collect(identity, service.PRIMARY)
    header = {key: value for key, value in row.items() if key != 'arms'}
    if signature(current) != signature(header) or signature(learned) != signature(
            row['arms'][study.CONTROL]):
        raise ValueError('the monitor tap changed the authenticated learner history')

    family, law, draw = identity
    field = dict(family=family, law=law, draw=draw, replay=signature(learned))
    data, _, charge, failed = roles.collection.evidence.gather(study.source, family, law,
        f'disclosed-monitor-reuse-check:{family}:{law}:{draw}', roles.FOLD,
        lambda commands, fallback: roles.collection.evidence.Uniform(commands, fallback, f'monitor-reuse:{draw}'))
    if failed or len(data) != roles.FOLD:
        raise ValueError('the role comparison needs a complete counterfactual scout assessment')
    independent = [tuple(map(roles.collection.unwrap, words[:len(commands)])) for words, commands, _ in data]
    result = []
    for clock, limit in row['clocks'].items():
        current = [trajectory for finish, trajectory in captures if row['switch'] <= finish <= limit]
        for count in BUDGETS:
            found = roles.infer(current[-count:-count // 2]) if len(current) >= count else None
            passed = bool(found and roles.check(current[-count // 2:], found)['passed'])
            transfer = bool(passed and roles.check(independent, found)['passed'])
            result.append(dict(field, clock=clock, available=len(current), measured=count, learned=found is not None,
                               repeated=passed, transfers_to_scout=transfer, scope_check_charge=charge))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    ids = set(study.DRAWS[::STRIDE])
    selected = [row for row in verification.verified_rows(study, args.verified_report)
                if row['draw'] in ids and row['law'] in ('stationary', study.NOMINATIONS[row['family']])]
    if len(selected) != 2 * len(study.NOMINATIONS) * len(ids):
        raise ValueError('require all prespecified authenticated monitoring identities')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [result for full in pool.map(replay, selected) for result in full])

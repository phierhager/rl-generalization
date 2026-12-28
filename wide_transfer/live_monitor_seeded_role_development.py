"""Reuse paid monitoring observations as tentative role evidence for a challenger."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import disclosed_ordered_roles_development as roles
from wide_transfer import live_role_quality_challenger_development as live


NAMESPACE = 'disclosed-live-monitor-seeded-roles'
RESERVED, DRAWS = 2326999, range(2327000, 2327008)
EXISTING, REUSE = ARMS = 'separate_role_scouts', 'monitor_seeded_roles'
BASE_MONITOR, BASE_CHALLENGE = live.monitor, live.challenge
FOLD = 6
CASES = tuple((family, law) for family, nominated in live.panel.NOMINATIONS.items()
              for law in ('stationary', nominated, 'aliased')) + ((live.panel.REFUSAL, 'unspecified'),)


def monitor(batch, method):
    base = BASE_MONITOR(batch, method)

    def factory(frame, interface):
        class Renewal(base(frame, interface)):
            def pair_wrapper(self, pair):
                original = super().pair_wrapper(pair)
                self.role_observations = []

                def capture(world, checked, reference, policy, mode, order, score, floor):
                    result = original(world, checked, reference, policy, mode, order, score, floor)
                    trial, value, baseline, _, receipts = result
                    good = (mode == self.capability.catalogue.ordinary and trial is not None and baseline is not None
                            and len(receipts) == 2 and all(valid for _, valid in receipts) and value >= floor)
                    if good:
                        words, actions, _ = live.core.histories(((trial, value),))[0]
                        self.role_observations.append(tuple(map(roles.collection.unwrap, words[:len(actions)])))
                        self.role_observations = self.role_observations[-2 * FOLD:]
                    return result

                return capture

        return Renewal

    return factory


def challenge(renewal, incumbent, reference, score, floor, method):
    words = getattr(renewal, 'role_observations', ())
    pattern = roles.infer(words[:FOLD]) if len(words) == 2 * FOLD else None
    if pattern is not None and not roles.check(words[FOLD:], pattern)['passed']:
        pattern = None
    return BASE_CHALLENGE(renewal, incumbent, reference, score, floor, method, role_seed=pattern)


def collect(identity, arm):
    with patch.object(live, 'NAMESPACE', NAMESPACE):
        if arm == EXISTING:
            return live.collect(identity, live.LEARNED)
        with patch.multiple(live, monitor=monitor, challenge=challenge):
            return live.collect(identity, live.LEARNED)


def evaluate(identity):
    family, law, draw = identity
    shared, output = None, []
    for arm in ARMS:
        header, trace = collect(identity, arm)
        if shared is not None and header != shared:
            raise ValueError('role evidence reuse must share the concealed change and assessment clocks')
        shared = header
        row = dict(family=family, law=law, draw=draw, arm=arm, refused=bool(trace.get('refused')), spent=trace['spent'])
        if not row['refused']:
            probes = trace['quality_challengers']
            seeds = [probe for probe in probes if probe.get('monitor_seed')]
            starts = {probe['handoff']: probe for probe in probes if 'handoff' in probe}
            approvals = [trial for trial in trace['trials'] if trial['start'] in starts and trial['approval']]
            if any(not trial['repair_challenges'] for trial in approvals):
                raise ValueError('role evidence reuse must preserve independent pressure entry')
            row.update(**{clock: score['gain'] for clock, score in trace['scores'].items()},
                       cumulative=trace['cumulative_gain'], active=trace['scores']['final']['active'], probes=len(probes),
                       seeded=len(seeds), seeded_fit=sum(bool(probe.get('checked_expansion')) for probe in seeds),
                       fresh_probes=sum(probe['start'] >= header['switch'] for probe in probes),
                       fresh_approvals=sum(starts[trial['start']]['start'] >= header['switch'] for trial in approvals),
                       approvals=len(approvals), charge=sum(receipt[2] for probe in probes for receipt in probe['source']),
                       raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                       assessment_loss=any(score['raw_loss'] for score in trace['scores'].values()))
        output.append(row)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    identities = ((family, law, draw) for (family, law), draw in product(CASES, (RESERVED,) if args.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for pair in pool.map(evaluate, identities) for row in pair])

"""Supply a public witness to isolate active-challenger discovery from entry cost."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import live_challenger_entry_cost_development as base


TAG = 'diagnostic_public_witness_challenger'
NAMESPACE = 'engineering-supplied-ordinary-challenger-dec20'
CASES = tuple((family, law) for family, law in base.CASES
              if family not in (base.SORBENT, base.panel.REFUSAL) and law != 'stationary')
RESERVED, DRAWS = 2322789, range(2322790, 2322798)
ARMS = 'incumbent', 'fitted_challenger', TAG
ORIGINAL_EXECUTABLE, ORIGINAL_RESTORE = base.parent.executable, base.parent.restore


class Witness:
    guards, table = {}, {}

    def __init__(self, family, law, reference):
        self.family, self.law = family, law
        task = base.panel.TASKS[family]
        self.policy = base.panel.witness(SimpleNamespace(task=object.__new__(task)), law)
        self.fallback, self.representation = reference.fallback, self

    def start(self, observation):
        try:
            return self.policy.representation.start(observation)
        except (TypeError, ValueError, IndexError, KeyError):
            return None

    def advance(self, state, command, observation):
        if state is None:
            return None
        try:
            return self.policy.representation.advance(state, command, observation)
        except (TypeError, ValueError, IndexError, KeyError):
            return None

    def action(self, state, remaining, abort=False):
        if state is None or abort:
            return self.fallback
        try:
            return self.policy.action(state, remaining)
        except (TypeError, ValueError, IndexError, KeyError):
            return self.fallback


def executable(policy):
    actor = policy.base
    if not isinstance(actor, Witness):
        return ORIGINAL_EXECUTABLE(policy)
    return (((base.live.TAG, TAG, (actor.family, actor.law)), ()),)


def restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, mode, payload = rules[0][0]
    if tag != base.live.TAG or mode != TAG:
        return ORIGINAL_RESTORE(underlying, reference, horizon, rules, evidence=evidence)
    return base.live.DeadlineController(Witness(*payload, reference))


class Supplied(base.Probe):
    def step(self, method):
        if len(self.histories) != base.REPEATS - 1:
            return super().step(method)
        def supplied(*_):
            law = self.world.regime if self.world.spent >= self.world.switch else 'stationary'
            return Witness(self.world.family, law, self.reference)

        with patch.object(base.parent, 'candidate', supplied):
            return super().step(method)


def measure(identity):
    family, law, draw = identity
    shared, rows = None, []
    for arm in ARMS:
        treatment = base.CONTROL if arm == base.CONTROL else base.COST
        with patch.object(base, 'NAMESPACE', NAMESPACE):
            if arm == TAG:
                with (patch.multiple(base.parent, restore=restore, executable=executable),
                      patch.object(base, 'Probe', Supplied)):
                    header, trace = base.collect(base.panel,identity,treatment)
            else:
                header, trace = base.collect(base.panel,identity,treatment)
        if shared is not None and shared != header:
            raise ValueError('match the current-law witness and fitted comparisons on the same hidden edit')
        shared = header
        probes = trace.get('ordinary_return_challenger', ())
        handoffs = {probe['handoff']:probe for probe in probes if 'handoff' in probe}
        approvals = [trial for trial in trace['trials'] if trial['start'] in handoffs and trial['approval']]
        if any(not trial['repair_challenges'] for trial in approvals):
            raise ValueError('an approved witness must also pass independent pressure entry')
        rows.append(dict(family=family,law=law,draw=draw,arm=arm,**{clock:s['gain'] for clock,s in trace['scores'].items()},
                         cumulative=trace['cumulative_gain'], probes=len(probes), handoffs=len(handoffs),
                         newest_start=max((probe['start'] for probe in probes),default=None),
                         fresh_probes=sum(probe['start'] >= header['switch'] for probe in probes),
                         approved=len(approvals), fresh_approved=sum(handoffs[t['start']]['start'] >= header['switch'] for t in approvals),
                         raw=trace['any_raw_loss'], paid=trace['paid_loss'], scope=trace['scope_failure'],
                         fit_charge=sum(sum(replay[2] for replay in probe['source']) for probe in probes),
                         admission_charge=sum(trial['finish']-trial['start'] for trial in approvals)))
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke', action='store_true')
    cli.add_argument('--output', type=Path, required=True)
    opts = cli.parse_args()
    identities = ((family,law,draw) for (family,law),draw in product(CASES,(RESERVED,) if opts.smoke else DRAWS))
    with ProcessPoolExecutor(max_workers=4) as pool:
        write_csv(opts.output, [row for group in pool.map(measure,identities) for row in group])

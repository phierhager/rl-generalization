"""Supply feasible public policies at the current protected admission boundary."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import clock_pressure_transfer_runner as service
from wide_transfer import matched_pressure_ordinals_development as spacing
from wide_transfer import matched_pressure_transfer_external as design
from wide_transfer import matched_pressure_transfer_external_tasks as tasks
from wide_transfer import witness_audit_boundary as boundary
from wide_transfer.envelope_learner import DeadlineController


NAMESPACE, TAG = 'disclosed-matched-pressure-witness-boundary', boundary.TAG
ARMS = boundary.ARMS
portfolio = service.BASE_LEARNER.live.portfolio
prior = portfolio.combined.baseline.prior
ORIGINAL_FIT, LOCAL_RESTORE, PORTFOLIO_RESTORE = prior.FIT, prior.restore_local, portfolio.base_restore


class FeasibleWitness:
    def __init__(self, family, law):
        self.family, self.law = family, law
        self.task = tasks.TASKS[family]
        template = design.template
        self.actor = template.Reference(template.PublicPolicy(self.task, law), template.unwrap)
        self.representation = self
        self.fallback, self.guards, self.table = self.actor.fallback, self.actor.guards, self.actor.table

    def allowed(self, observation):
        word = design.template.unwrap(observation)
        if not isinstance(word, int) or word < 0:
            return False
        instance = self.task
        if self.law == 'observation':
            word = (word - instance.offset) * pow(instance.scale, -1, instance.modulus) % instance.modulus
        if instance is tasks.Brusselator:
            return word < 16 * len(instance.profiles)
        if instance is tasks.LatentForecast:
            return word < 3
        content, ready = divmod(word, 2)
        token, history = divmod(content, 7 ** instance.stages)
        profile, step = divmod(token, instance.stages + 1)
        for _ in range(step):
            history, event = divmod(history, 7)
            if not event:
                return False
        return profile in instance.profiles and history == 0 and (not ready or step < instance.stages)

    def start(self, observation):
        return self.actor.start(observation) if self.allowed(observation) else None

    def advance(self, state, action, observation):
        return self.actor.advance(state, action, observation) if state is not None and self.allowed(observation) else None

    def action(self, state, remaining, abort=False):
        return self.actor.action(state, remaining) if state is not None and not abort else self.fallback

    def contradiction(self, _state, _action, _outcome):
        return False

    def record(self):
        return dict(family=self.family, law=self.law, supplied=True)


def witness_restore(underlying, reference, horizon, rules, *, evidence=False):
    tag, _, payload = rules[0][0]
    if tag == TAG:
        return DeadlineController(FeasibleWitness(*payload))
    return underlying(reference, horizon, rules, evidence=evidence)


def collect(identity, arm, namespace):
    offered = []
    with ExitStack() as hooks:
        hooks.enter_context(patch.object(service, 'BASE_RENEWAL', spacing.monitor(1)))
        if arm != boundary.LEARNED:
            hooks.enter_context(patch.object(boundary, 'ORIGINAL_FIT', ORIGINAL_FIT))
            hooks.enter_context(patch.multiple(prior, FIT=partial(boundary.fit, arm=arm, offered=offered),
                                              DECLARED_ROUTES=(*prior.DECLARED_ROUTES, TAG)))
            hooks.enter_context(patch.object(prior, 'restore_local', partial(witness_restore, LOCAL_RESTORE)))
            hooks.enter_context(patch.object(portfolio, 'base_restore', partial(witness_restore, PORTFOLIO_RESTORE)))
        result, _ = service.run(design, identity, namespace, service.FULL)
    trace, = result.pop('arms').values()
    if not trace.get('refused'):
        trace['supplied_witness'] = offered
    return result, trace


def compare(identity, namespace=NAMESPACE):
    shared = None
    paired = {}
    for arm in ARMS:
        row, paired[arm] = collect(identity, arm, namespace)
        if shared is not None and shared != row:
            raise ValueError('all feasible-policy comparisons need the same environment seed and clocks')
        shared = row
    return dict(shared, arms=paired)


def evaluate(identity):
    result = compare(identity)
    rows = []
    for arm, trace in result.pop('arms').items():
        row = dict(family=result['family'], law=result['law'], draw=result['draw'], arm=arm,
                   refused=bool(trace.get('refused')), spent=trace['spent'])
        if trace.get('refused'):
            rows.append(row)
            continue
        offered = trace['supplied_witness']
        row.update(**{phase: trace['scores'][phase]['gain'] for phase in ('early', 'sampled', 'final')},
                   cumulative=trace['cumulative_gain'], exposure=trace['exposed'], raw=trace['any_raw_loss'],
                   paid=trace['paid_loss'], scope=trace['scope_failure'],
                   supplied=sum(attempt['selected'] for attempt in offered),
                   supplied_approvals=sum(attempt['route'] == TAG and attempt['approval'] for attempt in trace['trials']),
                   ordinary_approvals=sum(attempt['route'] != TAG and attempt['approval'] for attempt in trace['trials']),
                   discovery_charge=sum(attempt['fit_charge'] for attempt in offered),
                   audit_charge=sum(attempt['audit_charge'] for attempt in trace['trials']))
        rows.append(row)
    return rows


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--first-draw', type=int, default=2275700)
    cli.add_argument('--draws', type=int, default=16)
    cli.add_argument('--workers', type=int, default=2)
    cli.add_argument('--output', type=Path, required=True)
    args = cli.parse_args()
    roster = ((family, law, draw) for family, draw in product(design.FAMILIES, range(args.first_draw, args.first_draw + args.draws))
              for law in design.regimes(family))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        write_csv(args.output, [row for cases in pool.map(evaluate, roster) for row in cases])

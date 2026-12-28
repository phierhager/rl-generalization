"""Fit to the available protected interaction count when full resets are costly."""

from contextlib import contextmanager
from unittest.mock import patch

from wide_transfer import adaptive_history_planning as registered
from wide_transfer import validated_structure_portfolio as predecessor


credit = predecessor.credit
transition = predecessor.base.transition
MIN_RESETS = 64


@contextmanager
def configured():
    with predecessor.configured():
        graph = registered.graph_build
        build_earlier = transition.BASE_BUILD
        quota = credit.RESETS

        def fit(build, arm, model, world, reference, capability, deadline, seed, floor, score):
            remaining = None

            def earlier(arm, model, world, reference, capability, deadline, seed, floor, score):
                nonlocal remaining
                options, status, evidence = build_earlier(arm, model, world, reference, capability,
                                                          deadline, seed, floor, score)
                if not options and status == 'complete':
                    cap = world.interface.horizon + 1
                    remaining = max(0, deadline - world.spent)
                    available = remaining // cap
                    if MIN_RESETS <= available < quota:
                        credit.RESETS = available
                return options, status, evidence

            with patch.object(credit, 'RESETS', quota), patch.object(transition, 'BASE_BUILD', earlier):
                proposals, status, report = graph(build, arm, model, world, reference, capability,
                                                   deadline, seed, floor, score)
                requested = credit.RESETS
            source = report.get('transition_fit')
            if source is not None and remaining is not None:
                receipts = source['receipts']
                if len(receipts) > requested or sum(charge for _, charge, _ in receipts) > remaining:
                    raise ValueError('authenticated resets must fit the requested quota and charged deadline')
                if remaining >= MIN_RESETS*(world.interface.horizon + 1) and source['status'] == 'fit_budget':
                    raise ValueError('the eligible quota must use the fitting allowance')
                report = dict(report, transition_fit=dict(source, prior_cap=remaining,
                                                          reset_quota=requested, target_quota=quota))
            return proposals, status, report

        with patch.object(registered, 'graph_build', fit):
            yield

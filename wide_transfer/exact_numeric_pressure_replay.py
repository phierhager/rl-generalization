"""Reuse an unchanged simulated service trace when a review variant never intervenes."""

from functools import partial
from unittest.mock import patch

from wide_transfer import live_numeric_transition_pressure_development as treatment


response = treatment.response
diagnostic = response.diagnostic
learner = response.learner


def track(batch, events):
    parent = response.BASE_MONITOR(batch)

    def factory(frame, roles):
        class Renewal(parent(frame, roles)):
            def pair_wrapper(self, pair):
                inherited = super().pair_wrapper(pair)

                def observe(native, checked, reference, policy, mode, order, score, floor):
                    result = inherited(native, checked, reference, policy, mode, order, score, floor)
                    self.numeric_pair = None
                    trial, value, baseline, _, receipts = result
                    actor = getattr(policy, 'base', None)
                    if (isinstance(actor, learner.Policy) and trial is not None and baseline is not None and value >= floor
                            and len(receipts) == 2 and all(valid for _, valid in receipts)
                            and mode == self.capability.catalogue.ordinary):
                        self.numeric_pair = actor, trial, checked.spent
                    return result

                return observe

            def watch_type(self, watch):
                inherited, renewal = super().watch_type(watch), self

                class Watch(inherited):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, **kwargs)
                        self.deadline = treatment.schedule_review(renewal)
                        self.forecast = None
                        self.warning = diagnostic.ordinal.OrdinalWatch(
                            f'{renewal.seed}:numeric-public-transition:{renewal.leases}', diagnostic.ALPHA)

                    def alarm(self, candidate, baseline):
                        cause = super().alarm(candidate, baseline)
                        if cause is not None or renewal.numeric_pair is None:
                            return cause
                        actor, trial, finish = renewal.numeric_pair
                        if finish >= self.deadline:
                            events.add(treatment.SCHEDULED)
                        if treatment.PRESSURE not in events:
                            if self.forecast is None:
                                self.forecast = diagnostic.Forecast(actor)
                            path = self.forecast.episode(trial)
                            if path is not None and (scores := self.forecast.update(path)) is not None:
                                if self.warning.observe(scores[0]):
                                    events.add(treatment.PRESSURE)
                        return None

                return Watch

        return Renewal

    return factory


def paired(panel, identity, namespace):
    events = set()
    with patch.object(response.spacing, 'monitor', partial(track, events=events)):
        shared, control = learner.collect(panel, identity, learner.FACTORED, namespace)
    traces = {treatment.CONTROL: control}
    scopes = ((treatment.SCHEDULED, treatment.schedule_review), (treatment.PRESSURE, None))
    for arm, schedule in scopes:
        if arm in events:
            header, traces[arm] = treatment.collect(panel, identity, namespace, schedule)
            if header != shared:
                raise ValueError('separate simulation changed the common assessment clock')
        else:
            traces[arm] = dict(control) if control.get('refused') else dict(
                control, numeric_transition_alarms=(), triggered_pressure=())
    return dict(shared, arms=traces), tuple(sorted(events))

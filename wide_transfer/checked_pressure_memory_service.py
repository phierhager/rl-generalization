"""Check live pressure and reuse verified sensing history on the original service clock."""

from functools import partial
from unittest.mock import patch

from wide_transfer import checked_signal_window_handoff_development as window_handoff
from wide_transfer import coherent_window_transfer_portfolio as previous
from wide_transfer import recurring_cadence_handoff_development as recurring_handoff
from wide_transfer import uncovered_route_pressure_service as pressure


learner = previous.learner
cadence_service, cadence = recurring_handoff.service, recurring_handoff.cadence
REFERENCE = previous.PRIMARY
PRESSURE, MEMORY, PRIMARY = 'checked_pressure', 'checked_memory_handoff', 'checked_pressure_and_memory'
ARMS = REFERENCE, PRESSURE, MEMORY, PRIMARY
NAMESPACE = 'held-out-checked-pressure-and-recurring-memory'


class MemoryRenewal(recurring_handoff.Renewal, window_handoff.Renewal):
    pass


class PressureMemoryRenewal(pressure.Renewal, MemoryRenewal):
    pass


def collect(trials, reference, cap, seed, archive, *, use_signal, window_counts):
    if archive and archive[0][0][0][0] == learner.window.TAG:
        return window_handoff.collect(trials, reference, cap, seed, archive, use_signal=use_signal,
                                      shape=window_counts, structural=True)
    return cadence_service.collect(trials, reference, cap, seed, archive, use_signal=use_signal)


def evaluate(design, identity, arm, namespace):
    recurring = arm in (MEMORY, PRIMARY)
    monitors = {REFERENCE: pressure.BASE_RENEWAL, PRESSURE: pressure.Renewal,
                MEMORY: partial(MemoryRenewal, capture_boundary=True),
                PRIMARY: partial(PressureMemoryRenewal, capture_boundary=True)}
    window_counts = dict(reassigned=0, reused_landmarks=0)
    cadence_counts = dict(handoff=0, passive_reuse=0)
    with (patch.object(learner.coherent, 'Renewal', monitors[arm]),
          patch.object(learner.coherent.development, 'learn', previous.opportunity.learn),
          patch.object(previous.service, 'summarize', previous.summarize)):
        if recurring:
            rebind = partial(recurring_handoff.rebind, counts=cadence_counts,
                             accept_return_alarm=True, capture_boundary=True)
            with (patch.object(learner, 'restore', cadence_service.restore),
                  patch.object(learner.window, 'collect', partial(collect, window_counts=window_counts)),
                  patch.object(learner.prior, 'DECLARED_ROUTES', (*learner.prior.DECLARED_ROUTES, cadence.TAG)),
                  patch.object(cadence_service, 'rebind', rebind),
                  patch.object(cadence, 'choose', recurring_handoff.early.choose)):
                result = learner.evaluate(design, identity, namespace, signal_fit=learner.timing.train)
        else:
            result = learner.evaluate(design, identity, namespace, signal_fit=learner.timing.train)
    trace, = result['arms'].values()
    if not trace.get('refused'):
        trace['monitor_handoff'] = {f'window_{name}': value for name, value in window_counts.items()}
        trace['monitor_handoff'].update({f'cadence_{name}': value for name, value in cadence_counts.items()})
    return result


def compare(design, identity, *, namespace=NAMESPACE):
    arms, shared = {}, None
    for arm in ARMS:
        result = evaluate(design, identity, arm, namespace)
        record, = result.pop('arms').values()
        if shared is not None and result != shared:
            raise ValueError('pair each intervention on identical environment histories and clocks')
        arms[arm], shared = record, result
    return dict(shared, arms=arms)

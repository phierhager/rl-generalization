"""Save compact outcomes from independently audited live service histories."""

import json
from hashlib import sha256
from unittest.mock import patch

from wide_transfer import live_transition_credit as learner
from wide_transfer import protected_transition_credit as credit
from wide_transfer import readout_response_window_study as window
from wide_transfer.monitored_composition_evaluation import live_at


PHASES = window.PHASES


def comparison():
    return patch.multiple(window.portfolio, ARMS=learner.ARMS, MARKERS=dict.fromkeys(learner.ARMS),
                          CONTROL=learner.READOUT, PRIMARY=learner.TRANSPORT, run=learner.run,
                          control=learner.control)


def raw_fitting_failure(attempt, floor):
    evidence = attempt['fitted']
    records = (*evidence.get('compact', {}).get('resets', ()), *evidence.get('numeric_resets', ()),
               *evidence.get('transition_fit', {}).get('receipts', ()))
    screening = evidence.get('transition_repair', {}).get('resets', ())
    timing = evidence.get('timing_resets', ())
    exchange = evidence.get('exchange_evidence', ())
    return (any(raw < floor or not valid for raw, _, valid in records)
            or any(raw < floor or not valid for _, _, raw, _, valid in screening)
            or any(raw < floor or not valid for _, raw, _, valid, _ in timing)
            or any(raw < floor or not valid for _, _, _, raw, _, valid in exchange))


class Evaluation(window.Evaluation):
    def case(self, family, law, draw):
        with patch.object(window, 'comparison', comparison):
            full = super().case(family, law, draw)
        wire = json.dumps(full, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        row = dict(task=family, family=family, law=law, draw=draw, arms={}, history_sha256=sha256(wire).hexdigest())
        if not self.families[family].qualified:
            row['arms'] = full['arms']
            return row

        floor, change = full['baseline']['value'], full['switch']
        cap = self.families[family].horizon + 1
        seed = f'{self.namespace}:{family}:{draw}'
        native = self.construct(family, law, change, f'training:{seed}')
        try:
            capability = native.pressure_capability()
        finally:
            native.close()
        width = full['ceiling'] - floor
        clocks = (*full['clocks'], full['early_clock'])
        for arm, result in full['arms'].items():
            receipt = result['receipt']
            learner.verify_attempts(receipt, capability, floor, cap, seed)
            attempts = receipt['attempts']
            incidents = [event['time'] for event in result['alarms']]
            fitting_failures = [attempt['start'] for attempt in attempts if raw_fitting_failure(attempt, floor)]
            repair_delays = [attempt['finish'] - change for attempt in attempts
                             if attempt['approved'] and attempt['start'] >= change]
            summary = dict(refused=False, spent=result['spent'], paid=result['paid'],
                           first_fit_charge=attempts[0]['audit']['start'] - attempts[0]['start'],
                           initial_approved=attempts[0]['approved'],
                           credit_fits=sum('transition_fit' in attempt['fitted'] for attempt in attempts),
                           fitted_cadence=any(bool(attempt['fitted'].get('transition_fit', {}).get('boundaries'))
                                              for attempt in attempts),
                           transported=sum(attempt['approved'] and attempt['fitted'].get('transition_repair', {}).get('chosen')
                                           is not None for attempt in attempts),
                           recertification=min(repair_delays, default=None), scores={})
            for phase, clock in zip(PHASES, clocks, strict=True):
                score = result['scores'][phase]
                ticket = live_at(result['timeline'], clock)
                summary['scores'][phase] = dict(gain=(score['offered_value']-floor)/width, active=score['active'],
                                                exposed=score['offered_disagreement'], harm=score['offered_harm'],
                                                transition_live=bool(ticket and ticket[1][0][0][0] == credit.TAG),
                                                live_loss=any(time <= clock for time in result['live_losses']),
                                                fit_loss=any(time <= clock for time in fitting_failures),
                                                false_alarm=any(time <= clock and (law == 'stationary' or time < change)
                                                                for time in incidents))
            row['arms'][arm] = summary
        return row

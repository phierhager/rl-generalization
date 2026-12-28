"""Quantify report dependence, wrapped readouts, and undisclosed parity edits."""

import argparse
from fractions import Fraction
from math import comb, tau
from pathlib import Path

from confirmatory.study import write_csv
from wide_transfer.persistent_report_external_tasks import CircularPhaseControl, ParityWiring


REPORT_ACCURACY = Fraction(885, 1000)
MEAN_TELEMETRY_PAYOUT = Fraction(989, 1000)
MEAN_WIRING_PAYOUT = Fraction(1979, 2000)


def majority(accuracy, reports):
    return sum(comb(reports, correct) * accuracy**correct * (1-accuracy)**(reports-correct)
               for correct in range(reports//2 + 1, reports + 1))


def telemetry_credit(accuracy):
    return MEAN_TELEMETRY_PAYOUT * (accuracy**5 + 4*accuracy**4*(1-accuracy))


def evidence():
    p = REPORT_ACCURACY
    literal = p * (1 - (1-p)**4) + (1-p)*p**4
    gains = dict(
        last_message=telemetry_credit(p),
        unweighted_packet_majority=telemetry_credit(literal),
        independent_measurement_majority=telemetry_credit(majority(p, 5)),
        forecast_if_all_packets_independent=telemetry_credit(majority(p, 7)),
    )
    for method, raw_gain in gains.items():
        yield dict(fixture='dependent_buffered_telemetry', quantity=method, value=float(raw_gain))

    bins = CircularPhaseControl.bins
    yield dict(fixture='stochastic_circular_phase_control', quantity='wrapped_one_bin_difference', value=tau/bins)
    yield dict(fixture='stochastic_circular_phase_control', quantity='linear_difference_for_same_words',
               value=tau*(bins-1)/bins)

    blind = Fraction(1, 1 << ParityWiring.items)
    yield dict(fixture='irreversible_parity_wiring', quantity='blind_completion_probability', value=float(blind))
    yield dict(fixture='irreversible_parity_wiring', quantity='no_completion_in_twelve_blind_trials',
               value=float((1-blind)**12))
    yield dict(fixture='irreversible_parity_wiring', quantity='worst_raw_gain_before_identifying_rewire',
               value=float(MEAN_WIRING_PAYOUT/2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    write_csv(args.output, list(evidence()))

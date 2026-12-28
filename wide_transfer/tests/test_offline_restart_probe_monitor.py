import unittest
from math import exp, log, prod
from random import Random

from wide_transfer.offline_protected_query_design import WORLDS
from wide_transfer.offline_restart_probe_monitor import RestartingEvidence, bounded_decline_log_factor, protected_log_factor
from wide_transfer.tests.test_offline_noisy_probe_evidence import protected_trace


def engineering_regimes():
    for seed, incumbent in enumerate(WORLDS):
        alternative = WORLDS[(seed + 4) % len(WORLDS)]
        switch = 37 + (19 * seed) % 29
        for changed in (False, True):
            rng = Random(f'restarting-parity-engineering:{seed}')
            monitor = RestartingEvidence()
            lifetime, lifetime_alarm = 0.0, None
            for clock in range(1, switch + 25):
                law = alternative if changed and clock >= switch else incumbent
                trace, category = protected_trace(rng, incumbent, law)
                log_factor = protected_log_factor(trace, category, incumbent, (0.0, 0.01))
                if monitor.alarm is None:
                    monitor.observe(log_factor)
                lifetime += log_factor
                if lifetime_alarm is None and lifetime >= monitor.threshold:
                    lifetime_alarm = clock
            yield dict(law=seed, changed=changed, switch=switch, stop=switch+24,
                       mixture_alarm=monitor.alarm, lifetime_alarm=lifetime_alarm)


class RestartMonitorTests(unittest.TestCase):
    def test_bounded_return_factor_across_outcome_distributions(self):
        for outcomes in ((0.8, 0.8), (0.6, 1.0), (0.2, 1.0, 1.0, 1.0), (0.7, 1.0)):
            expected = sum(exp(bounded_decline_log_factor(outcome, 0.8)) for outcome in outcomes) / len(outcomes)
            self.assertLessEqual(expected, 1.0 + 1e-12)
        with self.assertRaises(ValueError):
            bounded_decline_log_factor(0.4, 1.0)

    def test_streaming_mixture_equals_explicit_bank(self):
        factors = (0.5, 1.5, 1.1, 0.03, 2.0, 0.7)
        monitor = RestartingEvidence()
        for time, factor in enumerate(factors, start=1):
            bank = sum(prod(factors[start - 1:time]) / (start * (start + 1)) for start in range(1, time + 1))
            reserve = 1 / (time + 1)
            self.assertAlmostEqual(exp(monitor.observe(log(factor))), bank + reserve)

    def test_protected_monitor_keeps_power_after_long_clean_histories(self):
        rows = tuple(engineering_regimes())
        self.assertTrue(all(row['mixture_alarm'] is None for row in rows if not row['changed']))
        for row in rows:
            if row['changed']:
                self.assertTrue(row['switch'] <= row['mixture_alarm'] <= row['switch'] + 3)
                self.assertTrue(row['lifetime_alarm'] is None or row['lifetime_alarm'] > row['mixture_alarm'])

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from coverage_study import analyze, families, freeze, predict
from coverage_study.agents import STANDARD
from coverage_study.tasks import DEMANDS


TOTAL = 12*2**20


def study(names, split, final, curve=None, demands=DEMANDS):
    """Synthetic results. `final(agent, demand)` and `curve(agent, share)` give the gain."""
    rows = []
    for agent in names:
        for family in families.split(split):
            for demand in demands:
                for share in {1., *(1/d for d in DEMANDS)} if demand == 1 and curve else {1.}:
                    rows.append(dict(agent=agent, family=family.name, demand=demand, seed=0, final=int(share == 1.),
                                     interactions=TOTAL*share, gain=curve(agent, share) if demand == 1 and curve else final(agent, demand)))
    return rows


class ForecastTest(unittest.TestCase):
    def forecast(self, rows):
        return predict.predict(rows, families.split('heldout'), families.registry())

    def test_recovers_a_fixed_capacity(self):
        limits = dict(zip(STANDARD, (1, 2, 1.5, 2), strict=True))
        rows = study(STANDARD, 'calibration', lambda a, c: (1+min(limits[a], c)/c)/2, lambda a, share: 1.)
        output = self.forecast(rows)
        self.assertEqual(output['law'], 'capacity')
        for row in output['forecasts']:
            self.assertAlmostEqual(row['forecast'], (1+limits[row['agent']]/row['demand'])/2)

    def test_recovers_a_budget_per_rule(self):
        def curve(agent, share):
            return .5+.5*share**.7
        output = self.forecast(study(STANDARD, 'calibration', lambda a, c: curve(a, 1/c), curve))
        self.assertEqual(output['law'], 'budget')
        for row in output['forecasts']:
            self.assertAlmostEqual(row['forecast'], curve(None, 1/row['demand']), places=2)

    def test_abstains_for_agents_that_never_failed(self):
        output = self.forecast(study(STANDARD, 'calibration', lambda a, c: 1., lambda a, share: 1.))
        self.assertTrue(all(row['forecast'] is None and row['pass_chance'] is None for row in output['forecasts']))

    def test_agents_that_learned_nothing_get_no_forecast(self):
        with self.assertRaisesRegex(ValueError, 'nothing to forecast'):
            self.forecast(study(STANDARD, 'calibration', lambda a, c: .5, lambda a, share: .5))
        able = STANDARD[0]
        rows = study(STANDARD, 'calibration', lambda a, c: (1+1/c)/2 if a == able else .5)
        output = self.forecast(rows)
        self.assertEqual({row['agent'] for row in output['forecasts']}, {able})
        observed = predict.cells(study(STANDARD, 'heldout', lambda a, c: (1+1/c)/2 if a == able else .5))
        self.assertFalse(analyze.forecast_test(output['forecasts'], observed)['passed'])

    def test_refuses_heldout_inputs(self):
        with self.assertRaises(ValueError):
            self.forecast(study(STANDARD, 'heldout', lambda a, c: 1.))

    def test_scoring_separates_good_and_useless_forecasts(self):
        noise = np.random.default_rng(0)
        limits = dict(zip(STANDARD, (1, 2, 1.5, 2), strict=True))
        def gain(agent, demand):
            return (1+min(limits[agent], demand)/demand)/2
        output = self.forecast(study(STANDARD, 'calibration', gain, lambda a, share: 1.))
        observed = {key: value+noise.normal(0, .01) for key, value in
                    predict.cells(study(STANDARD, 'heldout', gain)).items()}
        self.assertTrue(analyze.forecast_test(output['forecasts'], observed)['passed'])
        flat = {key: .9 for key in observed}
        self.assertFalse(analyze.forecast_test(output['forecasts'], flat)['passed'])

    def test_causal_test_needs_the_surface_control(self):
        observed = {(a, 'x', c): {1: 1., 12: .5}[c] for a in STANDARD for c in (1, 12)}
        self.assertTrue(analyze.causal_test(observed, {(a, 'x'): .95 for a in STANDARD})['passed'])
        self.assertFalse(analyze.causal_test(observed, {(a, 'x'): .55 for a in STANDARD})['passed'])

    def test_band_test_catches_a_violation(self):
        row = dict(family='x', demand=6, limit=2, guess=1, gain=2/3, error=.001, expected=2/3)
        self.assertTrue(analyze.band_test([row]*3)['passed'])
        self.assertFalse(analyze.band_test([dict(row, gain=.8)]*3)['passed'])


class FreezeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        for name in ('LOCK', 'PREDICTIONS'):
            patcher = patch.object(freeze, name, self.path/f'{name}.json')
            patcher.start()
            self.addCleanup(patcher.stop)
        self.files = {'code.py': 'a'}
        patcher = patch.object(freeze, 'sources', lambda: dict(self.files))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_heldout_runs_need_forecasts(self):
        with self.assertRaisesRegex(ValueError, 'before any held-out run'):
            freeze.require_predictions()

    def test_the_freeze_needs_outside_families(self):
        with self.assertRaisesRegex(ValueError, 'outside authors'):
            freeze.seal(1, None, [])

    def test_changed_files_and_budgets_are_rejected(self):
        freeze.write_json(freeze.PREDICTIONS, {})
        with patch.object(freeze, 'OUTSIDE_FAMILIES', 0):
            freeze.seal(100, None, [])
        freeze.require_predictions(100, {})
        with self.assertRaisesRegex(ValueError, 'frozen budget'):
            freeze.require_predictions(200, {})
        with self.assertRaisesRegex(ValueError, 'already frozen'):
            freeze.ready()
        self.files['code.py'] = 'b'
        with self.assertRaisesRegex(ValueError, 'code.py'):
            freeze.require_predictions()


if __name__ == '__main__':
    unittest.main()

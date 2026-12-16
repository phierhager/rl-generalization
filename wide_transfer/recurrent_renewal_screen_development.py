"""Check for evidence of useful gain before charging a complete renewal audit."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import recurrent_option_online as runner
from wide_transfer import recurrent_option_online_development as development
from wide_transfer import recurrent_option_panel as disclosed
from wide_transfer.recurrent_option_learning import checked_reset, control


DRAWS = range(1842360, 1842372)
SCREEN_RESETS = 16
original_approval = runner.approval


def early_renewal(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *,
                  reserve=0, on_trial=None, compare_lower_bounds=False):
    """Prioritize a new fit after a renewal produces no observed positive return."""
    start, cap = checked.spent, checked.interface.horizon + 1
    settings = dict(reserve=reserve, on_trial=on_trial, compare_lower_bounds=compare_lower_bounds)
    args = (native, checked, reference, capability, proposal, floor, score, seed, minimum)
    if minimum is None or runner.TOTAL-start-reserve < (SCREEN_RESETS + runner.GAIN_RESERVE) * cap:
        return original_approval(*args, **settings)

    option = control(reference, checked.interface.horizon, proposal[2], evidence=True)
    ordinary, samples = capability.catalogue.ordinary, []
    for _ in range(SCREEN_RESETS):
        _, payout, charge, verified = checked_reset(native, checked, option, ordinary, floor, score)
        samples.append((payout, charge, verified))
        if not verified or payout < floor:
            reason = 'ordinary_loss' if verified else 'mode_mismatch'
            return None, dict(start=start, finish=checked.spent, status=reason, early_renewal_screen=tuple(samples))
        if payout > floor:
            active, proof = original_approval(*args, **settings)
            return active, dict(proof, early_renewal_start=start, early_renewal_screen=tuple(samples))

    return None, dict(start=start, finish=checked.spent, status='stale_gain', early_renewal_screen=tuple(samples))


def case(identity):
    outcomes = []
    for name, verify in (('original', original_approval), ('early_renewal_screen', early_renewal)):
        with patch.object(runner, 'approval', verify):
            rows = development.case(identity, verify=verify, late_renewal=True, overlap=True, compare_lower_bounds=False,
                                    panel=disclosed)
        outcomes.extend(dict(arm=name, **row) for row in rows)
    return outcomes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--workers', default=4, type=int)
    args = parser.parse_args()
    roster = [(family, law, draw) for family, spec in disclosed.FAMILIES.items() if spec.qualified
              for law, draw in product(disclosed.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for result in pool.map(case, roster, chunksize=3) for row in result]
    write_csv(args.output, rows)

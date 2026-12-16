"""Test short prospectively scheduled assurance under a continuously protected lease."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from math import log
from pathlib import Path
from random import Random

from confirmatory.study import write_csv
from online_split_audit import log_evidence, lower_mean
from wide_transfer.monitored_composition_transfer import MONITOR_TAIL, TOTAL
from wide_transfer.recurrent_option_learning import checked_reset, control, pressures
from wide_transfer.recurrent_option_online import GAIN_RESERVE, TAIL


NAMESPACE = 'disclosed-recurrent-pressure-admission'
DRAWS = range(1842660, 1842668)
RESET_REPEATS = 4


def short_admission(native, checked, reference, capability, proposal, floor, score, seed, minimum=None, *, reset=checked_reset):
    """Use the verified first-loss allocation for risk and fresh resets for entry gain."""
    if minimum is not None:
        raise ValueError('short entry uses a first-loss lease with no expiry-based renewal')
    horizon, start = checked.interface.horizon, checked.spent
    modes = pressures(capability)[:-1]
    jobs = list(modes) * RESET_REPEATS
    Random(f'recurrent-short-admission:{seed}').shuffle(jobs)
    ordinary = capability.catalogue.ordinary
    jobs.extend([ordinary] * GAIN_RESERVE)
    if start + (horizon+1)*len(jobs) > TOTAL:
        return None, dict(start=start, finish=start, status='lease_budget')

    policy = control(reference, horizon, proposal[2], evidence=True)
    evidence, gain = [], []
    for mode in jobs:
        _, raw, used, verified = reset(native, checked, policy, mode, floor, score)
        evidence.append((mode, raw, used, verified))
        if not verified or raw < floor:
            status = 'mode_mismatch' if not verified else 'ordinary_loss' if mode == ordinary else 'probe_loss'
            return None, dict(start=start, finish=checked.spent, status=status, entry_evidence=evidence)
        if mode == ordinary:
            gain.append(raw)

    positive = any(value > 0 for value in gain) if floor == 0. else log_evidence(gain, floor) > -log(TAIL)
    lower = lower_mean(gain, TAIL) - floor if positive else 0.
    record = dict(start=start, finish=checked.spent, entry_evidence=evidence, certified_gain=lower)
    if lower <= 0.:
        return None, dict(record, status='gain_unresolved')
    anchor = lower_mean(gain, MONITOR_TAIL)
    return (proposal, policy, anchor, TOTAL), dict(record, status='approved')


def case(task):
    from wide_transfer.recurrent_pressure_duration_development import continue_under_pressure
    from wide_transfer.recurrent_residual_online_development import compare

    variants = [('full_admission', dict(approval=continue_under_pressure)),
                ('short_admission', dict(approval=short_admission))]
    return list(compare(task, variants, NAMESPACE, metered=True))


def report(output, workers):
    from wide_transfer.recurrent_residual_development import PANELS

    tasks = [(index, family, law, draw) for index, panel in enumerate(PANELS)
             for family, spec in panel.FAMILIES.items() if spec.qualified
             for law, draw in product(panel.regimes(family), DRAWS)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = [row for batch in pool.map(case, tasks, chunksize=2) for row in batch]
    write_csv(output, records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    report(**vars(parser.parse_args()))

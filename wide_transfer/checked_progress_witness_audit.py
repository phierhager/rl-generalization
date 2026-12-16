"""Bound the chance a guard-free witness misses the frozen absolute-audit budget."""

import argparse
from pathlib import Path

from scipy.stats import beta, binom

from confirmatory.study import read_csv, write_csv
from online_split_audit import lower_mean
from online_study.learning import ALPHA
from wide_transfer import checked_progress_panel as design
from wide_transfer.certified_feedback_switch_study import WITNESS_DRAWS
from wide_transfer.checked_progress_live import ABSOLUTE_AUDIT
from wide_transfer.continual_evaluation import TOTAL
from wide_transfer.envelope_audit_development import REFERENCE_CHECKS
from wide_transfer.live_response_learner import ATTEMPT_OFFSET


MARGIN = .10
ATTEMPT_LIMIT = ATTEMPT_OFFSET + 3 * TOTAL


def study(witnesses, output):
    rows = []
    seal = design.lock()
    witness_tail = .05 / sum(len(design.regimes(family)) for family in design.WITNESSES)
    audit_tail = ALPHA / (2 * ATTEMPT_LIMIT * (ATTEMPT_LIMIT + 1))
    for family in design.WITNESSES:
        spec = design.FAMILIES[family]
        attempts = (ABSOLUTE_AUDIT - 2 * REFERENCE_CHECKS) // (spec.horizon + 1)
        enough = next((n for n in range(1, attempts + 1)
                       if lower_mean([0.] * (attempts - n) + [MARGIN / (1 - spec.baseline)] * n, audit_tail) > 0), None)
        if enough is None:
            raise ValueError(f'no equivalent witness count can pass the implementation in {family}')
        for law in design.regimes(family):
            draws = read_csv(witnesses / f'{family}-{law}' / 'draws.csv')
            if (sorted(int(row['draw']) for row in draws) != list(WITNESS_DRAWS)
                    or any(row['family'] != family or row['regime'] != law or row['lock'] != seal for row in draws)):
                raise ValueError(f'the original independent witness is incomplete in {family}/{law}')
            sufficient = sum(float(row['value']) >= spec.baseline + MARGIN for row in draws)
            lower = beta.ppf(witness_tail, sufficient, len(draws) - sufficient + 1) if sufficient else 0.
            rows.append(dict(family=family, regime=law, draws=len(draws), margin=MARGIN, successes=sufficient,
                             reset_success_lower=float(lower), available_audit_episodes=attempts,
                             sufficient_positive_episodes=enough, audit_attempt_limit=ATTEMPT_LIMIT,
                             failure_upper=float(binom.cdf(enough - 1, attempts, lower))))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--witnesses', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    study(**vars(parser.parse_args()))

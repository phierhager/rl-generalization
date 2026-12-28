"""Plan outer sample sizes for a baseline-relative oracle claim."""

import argparse
from math import ceil, log, log1p
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from confirmatory.study import write_csv
from online_study.learning import BET_FRACTIONS
from wide_transfer.bank_repair_transfer import ARMS
from wide_transfer.study import ALPHA_GAIN
from wide_transfer.triggered_audit_transfer import PHASES


def ideal_counts(reference, deployment, target, tail):
    """Find the ideal constant-path counts for unit oracle payout and bounded raw values."""
    if not 0 <= reference < 1 or not 0 < target < deployment <= 1 or not 0 < tail < 1:
        raise ValueError("an ideal operating policy needs positive room above the target")
    margin = (deployment - target) * (1. - reference)
    threshold = -log(tail)
    necessary = ceil(threshold / log1p(margin))
    increments = np.log1p(BET_FRACTIONS * margin)

    def evidence(count):
        return logsumexp(count * increments) - log(len(increments))

    first, last = necessary, 2 * necessary
    while evidence(last) <= threshold:
        last *= 2
    while first < last:
        middle = (first + last) // 2
        if evidence(middle) > threshold:
            last = middle
        else:
            first = middle + 1
    return margin, necessary, first


def report(output):
    tail = ALPHA_GAIN / (6 * len(ARMS) * len(PHASES) * 15)
    rows = []
    for reference in (.20, .60, .84, .85, .90):
        for assignment in (1., .95):
            for target in (.8, .9):
                margin, necessary, estimated = ideal_counts(reference, assignment, target, tail)
                rows.append(dict(reference=reference, ideal_operational_assignment=assignment, target=target, tail=tail,
                                 ideal_margin=margin, necessary_constant_path_draws=necessary,
                                 minimum_for_registered_mean_test=estimated))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    report(parser.parse_args().output)

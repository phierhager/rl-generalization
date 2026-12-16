"""Map operational duty to harm using complete role-blind withdrawal paths."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from scipy.optimize import brentq

from confirmatory.study import write_csv
from wide_transfer.localized_repair_diagnostics import attribution, groups
from wide_transfer.localized_repair_transfer import ARMS
from wide_transfer.monitored_composition_transfer import LIVE_PROBABILITY
from wide_transfer.stochastic_effects import lower_event
from wide_transfer.study import upper_binomial
from wide_transfer.triggered_audit_transfer import PHASES


@dataclass(frozen=True)
class Survival:
    mean: tuple[float, ...]
    lower: tuple[float, ...]
    upper: tuple[float, ...]


def survival(counts, leases, tail):
    """Bound each raw-loss survival probability with a per-endpoint tail."""
    if (not counts or type(leases) is not int or leases < 1 or not 0 < tail < 1
            or any(type(count) is not int or not 0 <= count <= leases for count in counts)):
        raise ValueError("provide one raw-loss count per independent draw and a valid lease limit")
    n = len(counts)
    hits = tuple(sum(count >= step for count in counts) for step in range(1, leases + 1))
    return Survival(tuple(hit / n for hit in hits), tuple(lower_event(hit, n, tail) for hit in hits),
                    tuple(upper_binomial(hit, n, tail) for hit in hits))


def operational_harm(probability, raw_survival):
    """Average the chance of at least one operational loss over protected traces."""
    return sum(probability * (1. - probability) ** index * survival for index, survival in enumerate(raw_survival))


def largest_role(limit, raw_survival):
    """Find the largest constant operational assignment allowed by these inputs."""
    if (not raw_survival or not 0 < limit < 1 or not 0 <= raw_survival[-1] <= raw_survival[0] <= 1
            or any(high < low for high, low in zip(raw_survival, raw_survival[1:]))):
        raise ValueError("provide a harm limit and nonincreasing survival probabilities")
    if operational_harm(1., raw_survival) <= limit:
        return 1.
    return brentq(lambda probability: operational_harm(probability, raw_survival) - limit, 0., 1.)


def report(source, output):
    collected = groups(source)
    leases, harm_limit = 2, .05
    tail = .05 / (2 * leases * len(ARMS) * len(PHASES) * len(collected))
    result = []
    for (family, regime), rows in sorted(collected.items()):
        for index, phase in enumerate(PHASES):
            for stage in attribution(rows, phase):
                arm = stage["arm"]
                counts = [sum(alarm["cause"] == "raw_loss" and alarm["time"] <= row["clocks"][index]
                              for alarm in row["arms"][arm]["alarms"]) for row in rows]
                bounds = survival(counts, leases, tail)
                duty = largest_role(harm_limit, bounds.upper)
                ceiling = largest_role(harm_limit, bounds.lower)
                recovery = stage["offered_fraction_of_reference_relative_witness"]
                result.append(dict(family=family, regime=regime, phase=phase, arm=arm, draws=len(rows),
                                   first_raw_loss_draws=sum(count >= 1 for count in counts),
                                   second_raw_loss_draws=sum(count >= 2 for count in counts),
                                   registered_duty_harm_upper=operational_harm(LIVE_PROBABILITY, bounds.upper),
                                   harm_lower_at_80pct_duty=operational_harm(.80, bounds.lower),
                                   harm_lower_at_90pct_duty=operational_harm(.90, bounds.lower),
                                   supported_constant_duty=duty, constant_duty_not_ruled_out=ceiling,
                                   offered_fraction_of_witness_at_supported_duty=None if recovery is None
                                   else recovery * duty / LIVE_PROBABILITY))
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    report(**vars(parser.parse_args()))

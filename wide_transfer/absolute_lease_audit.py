"""Certify a single current-law service lease using protected outcome evidence."""

from dataclasses import dataclass
from math import expm1, log, log1p
from random import Random

from online_split_audit import log_evidence, lower_mean
from wide_transfer.challenge_lease_bound import design


@dataclass(frozen=True)
class ProtectedModes:
    """Reset mixtures and independently established limits for a fixed policy."""

    ordinary: str
    names: tuple[str, ...]
    mixtures: tuple[tuple[float, ...], ...]
    stratum_harm_upper: tuple[float, ...]


@dataclass(frozen=True)
class Observation:
    raw_payout: float
    interactions: int
    verified_mode: bool


@dataclass(frozen=True)
class LeaseAudit:
    status: str
    required_pressure_resets: int | None
    gain_lower: float | None
    pressure: tuple[tuple[str, Observation], ...]
    ordinary: tuple[Observation, ...]

    @property
    def approved(self):
        return self.status == 'approved'

    @property
    def interactions(self):
        return sum(trial.interactions for _, trial in self.pressure) + sum(trial.interactions for trial in self.ordinary)


@dataclass(frozen=True)
class LeasePlan:
    service_episodes: int
    audit_allowance: int
    required_pressure_resets: int


def pressure_design(catalogue, lease, risk, operation, tail):
    if (len(set(catalogue.names)) != len(catalogue.names) or catalogue.ordinary not in catalogue.names
            or len(catalogue.names) != len(catalogue.mixtures)):
        raise ValueError('each declared reset needs one mixture and a unique mode label')
    current = catalogue.mixtures[catalogue.names.index(catalogue.ordinary)]
    episode_risk = -expm1(log1p(-risk / operation) / lease)
    return design(current, catalogue.mixtures, episode_risk, tail=tail, stratum_upper=catalogue.stratum_harm_upper)


def longest_feasible_lease(catalogue, *, remaining, episode_cap, max_lease, ordinary_reserve,
                           operation=.95, risk=.05, pressure_tail=.0125, max_pressure_trials=384):
    """Reserve an incumbent comparison and a candidate episode per future request."""
    if (type(episode_cap) is not int or episode_cap < 1 or type(remaining) is not int or remaining < 0
            or type(ordinary_reserve) is not int or ordinary_reserve < 1 or type(max_lease) is not int or max_lease < 1
            or type(max_pressure_trials) is not int or max_pressure_trials < 0
            or not 0 < risk < operation <= 1 or not 0 < pressure_tail < 1):
        raise ValueError('provide an interaction budget, a lease cap and independent verification reserves')
    if catalogue is None:
        return None
    slots = remaining // episode_cap
    best, low, high = None, 1, min(max_lease, (slots - ordinary_reserve) // 2)
    while low <= high:
        lease = (low + high) // 2
        required = pressure_design(catalogue, lease, risk, operation, pressure_tail).required_trials
        capacity = min(max_pressure_trials, slots - ordinary_reserve - 2 * lease)
        if required is not None and required <= capacity:
            best = LeasePlan(lease, remaining - 2 * lease * episode_cap, required)
            low = lease + 1
        else:
            high = lease - 1
    return best


def certify(catalogue, collect, *, baseline, episode_cap, remaining, lease, seed,
            operation=.95, risk=.05, pressure_tail=.0125, gain_tail=.0125,
            max_pressure_trials=384, ordinary_trials=96, ordinary_reserve=None):
    """Meter one precommitted pressure audit and a fresh ordinary gain check.

    The caller supplies independently established mode mixtures, stratum risk caps,
    and protected complete episodes. Positive certification applies to the stated
    number of service episodes under a stable law compatible with those claims.
    """
    if (type(lease) is not int or lease < 1 or type(remaining) is not int or remaining < 0
            or type(episode_cap) is not int or episode_cap < 1 or not 0 < risk < operation <= 1
            or not 0 < pressure_tail < 1 or not 0 < gain_tail < 1 - pressure_tail or not 0 <= baseline < 1
            or type(max_pressure_trials) is not int or max_pressure_trials < 0
            or type(ordinary_trials) is not int or ordinary_trials < 1):
        raise ValueError('provide a fixed bounded lease, positive audit capacity, and valid error allowances')
    if catalogue is None:
        return LeaseAudit('no_protected_model', None, None, (), ())
    if ordinary_reserve is not None and (type(ordinary_reserve) is not int or not 0 < ordinary_reserve <= ordinary_trials):
        raise ValueError('the ordinary reserve must fit the fixed maximum of ordinary trials')
    adaptive = ordinary_reserve is not None
    ordinary_reserve = ordinary_trials if ordinary_reserve is None else ordinary_reserve
    test = pressure_design(catalogue, lease, risk, operation, pressure_tail)
    required = test.required_trials
    budget = min(max_pressure_trials, remaining // episode_cap - ordinary_reserve)
    if required is None:
        return LeaseAudit('unidentified', None, None, (), ())
    if required > budget:
        return LeaseAudit('budget', required, None, (), ())

    def observe(mode, phase, index):
        trial = collect(mode, phase, index)
        if not (0. <= trial.raw_payout <= 1. and type(trial.interactions) is int
                and 0 < trial.interactions <= episode_cap and type(trial.verified_mode) is bool):
            raise ValueError('the protected outcome must fit the announced episode allowance')
        return trial

    draws = Random(f'absolute-lease-mode:{seed}')
    sampled, ordinary = [], []
    for index in range(required):
        name = draws.choices(catalogue.names, weights=test.probabilities, k=1)[0]
        trial = observe(name, 'pressure', index)
        sampled.append((name, trial))
        if not trial.verified_mode:
            return LeaseAudit('mode_mismatch', required, None, tuple(sampled), ())
        if trial.raw_payout < baseline:
            return LeaseAudit('probe_loss', required, None, tuple(sampled), ())
    ordinary_limit = min(ordinary_trials, remaining // episode_cap - required)
    values = []
    for index in range(ordinary_limit):
        trial = observe(catalogue.ordinary, 'ordinary', index)
        ordinary.append(trial)
        if not trial.verified_mode:
            return LeaseAudit('mode_mismatch', required, None, tuple(sampled), tuple(ordinary))
        if trial.raw_payout < baseline:
            return LeaseAudit('ordinary_loss', required, None, tuple(sampled), tuple(ordinary))
        values.append(trial.raw_payout)
        if adaptive and (trial.raw_payout > 0. if baseline == 0. else log_evidence(values, baseline) > -log(gain_tail)):
            gain = lower_mean(values, gain_tail) - baseline
            if gain > 0.:
                return LeaseAudit('approved', required, gain, tuple(sampled), tuple(ordinary))
    gain = lower_mean(values, gain_tail) - baseline
    status = 'approved' if gain > 0. else 'gain_unresolved'
    return LeaseAudit(status, required, gain, tuple(sampled), tuple(ordinary))

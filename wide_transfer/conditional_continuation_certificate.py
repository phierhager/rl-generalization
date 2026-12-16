"""Certify combinations of complete logged continuations after a common prefix."""

from dataclasses import dataclass

import numpy as np

from online_split_audit import lower_mean


@dataclass(frozen=True)
class Bound:
    programs: tuple[int, ...]
    gain_lower: float
    harm_upper: float
    conditional_harm_margin_upper: float
    departure_lower: float
    certified: bool
    conditional_certified: bool


@dataclass(frozen=True)
class Candidate:
    complete: Bound
    scoped: Bound
    missing_mass: float


def bounded_lower(values, minimum, maximum, tail):
    normalized = np.clip((values-minimum)/(maximum-minimum), 0., 1.)
    return minimum+(maximum-minimum)*lower_mean(normalized, tail)


def certify(contexts, assigned, payouts, behavior, policies, reference, baseline, *,
            minimum_propensity=.25, harm_limit=.05, gain_target=0., alpha=.05):
    """Compute simultaneous fixed-cohort bounds under a common current outcome law.

    The data use an independent, recorded continuation assignment after the
    shared public prefix. A row of behavior gives the logger's probabilities
    at that context. A row of policies gives a frozen policy's program for
    every context. The reference program pays baseline after every prefix.
    Indexed programs are complete continuations, including their stopping
    behavior. Departure is the probability of selecting another program.
    """
    contexts, assigned, payouts, behavior, policies = map(np.asarray, (contexts, assigned, payouts, behavior, policies))
    if (behavior.ndim != 2 or not behavior.size or behavior.shape[1] < 2
            or not np.isfinite(behavior).all() or np.any(behavior < 0.)
            or not np.allclose(behavior.sum(axis=1), 1., rtol=0., atol=1e-12)):
        raise ValueError('provide a normalized assignment menu for each public context')
    n_contexts, n_programs = behavior.shape
    if (contexts.ndim != 1 or not contexts.size or contexts.dtype.kind not in 'iu'
            or assigned.shape != contexts.shape or assigned.dtype.kind not in 'iu'
            or not np.all((0 <= contexts) & (contexts < n_contexts))
            or not np.all((0 <= assigned) & (assigned < n_programs))
            or np.any(behavior[contexts, assigned] <= 0.)):
        raise ValueError('every logged assignment must identify its context and a program with positive propensity')
    if (payouts.shape != contexts.shape or not np.all((0. <= payouts) & (payouts <= 1.))
            or policies.ndim != 2 or not len(policies) or policies.shape[1] != n_contexts or policies.dtype.kind not in 'iu'
            or not np.all((0 <= policies) & (policies < n_programs))):
        raise ValueError('provide one bounded outcome per trial and one program per context for every policy')
    if (type(reference) is not int or not 0 <= reference < n_programs or not 0. < baseline < 1.
            or not 0. < minimum_propensity <= 1. or not 0. < harm_limit < 1.
            or not 0. <= gain_target < 1. or not 0. < alpha < 1.):
        raise ValueError('invalid reference, support criterion, or testing threshold')
    if np.any(payouts[assigned == reference] != baseline):
        raise ValueError('the logged reference payouts contradict the fixed retreat value')

    context_ids = np.arange(n_contexts)
    nominal_range = 1./minimum_propensity
    if not np.isfinite(nominal_range):
        raise ValueError('the minimum propensity must give a finite evidence weight')
    tail = alpha/(8*len(policies))
    loss = payouts < baseline

    def bound(programs, weight, missing, departure):
        gain = weight*(payouts-baseline)-baseline*missing
        harm = weight*loss + missing
        gain_lower = max(-baseline, bounded_lower(gain, -baseline*nominal_range, (1.-baseline)*nominal_range, tail))
        harm_upper = min(1., -bounded_lower(-harm, -nominal_range, 0., tail))
        margin = harm - harm_limit*departure
        conditional_upper = min(1.-harm_limit, -bounded_lower(-margin, harm_limit-nominal_range, harm_limit, tail))
        departure_lower = lower_mean(departure, tail)
        certified = gain_lower > gain_target and harm_upper <= harm_limit
        return Bound(tuple(map(int, programs)), gain_lower, harm_upper, conditional_upper, departure_lower,
                     certified, certified and conditional_upper <= 0.)

    results = []
    for policy in policies:
        approved = behavior[context_ids, policy] >= minimum_propensity
        changes = policy[contexts] != reference
        covered = changes & approved[contexts]
        missing = changes & ~covered
        matches = covered & (assigned == policy[contexts])
        weight = np.divide(matches, behavior[contexts, assigned])
        full = bound(policy, weight, missing, changes)
        scoped = bound(np.where(approved, policy, reference), weight, np.zeros_like(missing), covered)
        results.append(Candidate(full, scoped, float(missing.mean())))
    return tuple(results)


def maximize_departure(candidates, *, conditional=False):
    """Select the certified policy with the largest lower bound on departure."""
    choices = [bound for candidate in candidates for bound in (candidate.complete, candidate.scoped)
               if (bound.conditional_certified if conditional else bound.certified)]
    return max(choices, key=lambda item: (item.departure_lower, item.gain_lower), default=None)

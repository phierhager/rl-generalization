"""Compare two fitting estimators with known exposure structure in supplier engineering."""

import argparse
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from confirmatory.study import write_csv
from wide_transfer import combined_external_panel as task
from wide_transfer import persistent_event_feedback as event
from wide_transfer.combined_external_tasks import JointSupplierOffers
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.recurrent_randomized_history import Assignment, Probe, model
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_tasks import FAST, KEEP
from wide_transfer.transport_learner import CheckedTrials
from wide_transfer.triggered_audit_panel import raw_return


GROUPS = tuple((token, token + 1) for token in JointSupplierOffers.OFFER)
REQUESTS = range(JointSupplierOffers.REQUEST, JointSupplierOffers.REQUEST + 3)
KEYS = tuple(product(REQUESTS, *GROUPS))
COUNTS = 12, 24, 48, 96, 128
ASSESSED_FITTING_COUNTS, ASSESSMENT_DRAWS = (12, 48), 96


class Acquire:
    guards, table = {}, {}

    def __init__(self, fallback):
        self.fallback = fallback
        self.representation = self

    def start(self, observation):
        return observation

    def advance(self, _context, _action, observation):
        return observation

    def action(self, observation, _remaining, abort=False):
        if abort:
            return self.fallback
        return FAST if observation in JointSupplierOffers.QUERY else KEEP


def trials(world, count, seed, fitted=None):
    capability = world.pressure_capability()
    reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
    reference = Acquire(world.interface.fallback)
    memory = event.EventMemory(GROUPS)
    supported = frozenset(KEYS)
    fixed = None if fitted is None else {(*key, False): command for key, command in fitted.items()}
    samples, signed_visits = [], []
    for index in range(count):
        assignment = Assignment(f'{seed}:{index}', DRIVE) if fixed is None else fixed
        actor = DeadlineController(event.PersistentFeedback(reference, memory.groups, assignment, supported, evidence=True))
        episode, payoff, _, authenticated = authenticated_reset(
            world, reader, actor, capability.catalogue.ordinary, world.baseline, lambda trial: raw_return(world, trial))
        if not authenticated:
            raise ValueError('the comparison requires a verified protected reset')
        visits = Counter(key for key in event.reached_keys(memory, event.readings(episode)) if key in supported)
        if sum(visits.values()) != JointSupplierOffers.jobs:
            raise ValueError('the supplied information policy must retain both quotes in every lot')
        samples.append(Probe(False, assignment, payoff))
        signed_visits.append([visits[key] if assignment.get((*key, False)) == DRIVE[1] else -visits[key] for key in KEYS])
    return samples, np.array(signed_visits)


def preferred(key, law):
    request, left, right = key
    bits = tuple(token-origin for token, origin in zip((left, right), JointSupplierOffers.OFFER, strict=True))
    choice = JointSupplierOffers.grade(bits, request-JointSupplierOffers.REQUEST)
    return DRIVE[choice ^ int(law == 'objective')]


def fit_signed_visits(samples, visits):
    design = visits - visits.mean(axis=0)
    payoff = np.array([row.raw for row in samples])
    return np.linalg.solve(design.T @ design + .25*np.eye(len(KEYS)), design.T @ (payoff-payoff.mean()))


def report(output):
    results = []
    for law in ('stationary', 'objective'):
        environment = task.Episodes(task.MEMORY_FAMILY, law, 0, f'controlled-visit-fit:{law}')
        samples, visits = trials(environment, max(COUNTS), f'{law}:assign')
        for count in COUNTS:
            observed = visits[:count]
            support = [{DRIVE[int(sign > 0)] for sign in column if sign} for column in observed.T]
            weighted = fit_signed_visits(samples[:count], observed)
            unweighted = model(samples[:count], KEYS, DRIVE)
            policies = {
                'signed_visit_counts': {key: DRIVE[int(sign >= 0)] for key, sign in zip(KEYS, weighted, strict=True)},
                'randomized_assignments': {key: DRIVE[int(np.argmax(effect))]
                                           for key, effect in zip(KEYS, unweighted, strict=True)},
            }
            for label, policy in policies.items():
                assessment = None
                if count in ASSESSED_FITTING_COUNTS:
                    fresh = task.Episodes(task.MEMORY_FAMILY, law, 0, f'{law}:evaluation')
                    held_out, _ = trials(fresh, ASSESSMENT_DRAWS, f'{law}:evaluate', policy)
                    assessment = mean((item.raw-fresh.baseline)/fresh.task.width for item in held_out)
                results.append(dict(law=law, fitting_draws=count, estimator=label, contexts=len(KEYS),
                                    correct_contexts=sum(policy[key] == preferred(key, law) for key in KEYS),
                                    contexts_with_no_visits=sum(not seen for seen in support),
                                    contexts_with_partial_support=sum(len(seen) < len(DRIVE) for seen in support),
                                    unsupported_commands=sum(policy[key] not in seen for key, seen in zip(KEYS, support, strict=True)),
                                    independent_raw_gain=assessment))
    write_csv(output, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    report(parser.parse_args().output)

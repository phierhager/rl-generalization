"""Measure the independent gain of screened policies before changing admission."""

from hashlib import sha256
import json
from unittest.mock import patch

from wide_transfer import live_checked_representation_external as design
from wide_transfer import live_terminal_repair_study as terminal


ARM = design.study.PRIMARY
NAMESPACE = 'disclosed-checked-representation-admission-diagnostic'
TRIALS = 256
SHADOW_ROLES = ('stationary', 'edited')


def digest(record):
    return sha256(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def score_candidate(family, law, seed, rules, count):
    recorded = []
    authenticated = terminal.authenticated_reset

    def record(*args, **kwargs):
        result = authenticated(*args, **kwargs)
        _, value, charge, valid = result
        recorded.append((value, charge, valid))
        return result

    with patch.multiple(terminal, ASSESSMENTS=count, authenticated_reset=record):
        result = terminal.score(family, law, seed, rules)
    if len(recorded) != count or result['valid'] != all(row[2] for row in recorded):
        raise ValueError('candidate comparisons require every authenticated assessment receipt')
    return recorded


def score_witness(family, law, seed, count):
    world = design.Episodes(family, law, 0, f'{seed}:assessment')
    try:
        scope = world.pressure_capability()
        if scope.catalogue.stratum_harm_upper[0] != 0.:
            raise ValueError('the witness comparison requires an authenticated neutral scope')
        check = terminal.CheckedTrials(terminal.EvidenceEpisodes(world, world.read_before_action))
        policy = design.template.witness(world, law)
        receipts = []
        for _ in range(count):
            _, value, charge, valid = terminal.authenticated_reset(
                world, check, policy, scope.catalogue.ordinary, world.baseline, lambda _: world.raw)
            receipts.append((value, charge, valid))
        if sum(row[1] for row in receipts) != world.spent:
            raise ValueError('count every protected witness interaction')
        return receipts
    finally:
        world.close()


def observe(identity, *, namespace=NAMESPACE, count=TRIALS):
    """Observe the first candidate offered for admission without changing the live service."""
    registered = terminal.summarize
    readings = []
    family, law, draw = identity

    def summarize(task, condition, seed, history, change, clocks):
        result = registered(task, condition, seed, history, change, clocks)
        proposal = next((attempt for attempt in history.get('attempts', ()) if attempt['rules']), None)
        if proposal is None:
            readings.append(None)
            return result
        rules = proposal['rules']
        audit = proposal['audit']
        observed = dict(start=proposal['start'], audit_start=audit['start'], finish=proposal['finish'],
                        status=audit['status'], rule_sha256=digest(rules), audit=audit.get('entry_evidence', ()))
        observed['shadows'] = {}
        for role, regime in zip(SHADOW_ROLES, ('stationary', law), strict=True):
            stream = f'{seed}:shadow:{role}'
            observed['shadows'][role] = dict(law=regime,
                                            candidate=score_candidate(family, regime, stream, rules, count),
                                            witness=score_witness(family, regime, stream, count))
        readings.append(observed)
        return result

    with patch.object(terminal, 'summarize', summarize):
        header, trace = design.study.learner.collect(design, identity, ARM, namespace=namespace)
    if len(readings) != 1 or header['draw'] != draw:
        raise ValueError('the passive observation must follow one registered controller history')
    proposal = readings[0]
    if proposal is not None:
        signed_status = next(attempt['status'] for attempt in trace['trials'] if attempt['start'] == proposal['start'])
        if signed_status != proposal['status']:
            raise ValueError('record the original gain and pressure verdict')
        screen = next((event for event in trace['binding_events']
                       if event['start'] == proposal['start'] and event['accepted']), None)
        proposal['screen'] = None if screen is None else dict(screen['measured'])[screen['mode']]
    return dict(family=family, law=law, draw=draw, switch=header['switch'], trace_sha256=digest(trace),
                offered=proposal)

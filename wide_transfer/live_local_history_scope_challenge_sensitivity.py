"""Measure protected check sensitivity for the controller in the recorded loss."""

import argparse
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import read_json, write_csv
from wide_transfer import first_harm_commitment_replay as audit
from wide_transfer import live_local_history_scope_study as design
from wide_transfer import live_local_history_scope_path_attribution as paths
from wide_transfer.verify import ROOT


RESETS = 192
terminal = paths.terminal
INCIDENTS = ROOT / 'wide_transfer/live-local-history-scope-loss-commitment.json'


def assess(family, law, seed, rules, mode):
    reset, evidence = terminal.authenticated_reset, []

    def pressure(native, checked, policy, _ordinary, floor, score):
        outcome = reset(native, checked, policy, mode, floor, score)
        evidence.append(outcome)
        return outcome

    with patch.multiple(terminal, authenticated_reset=pressure, ASSESSMENTS=RESETS):
        score = terminal.score(family, law, seed, rules)
    if len(evidence) != RESETS or not score['valid']:
        raise ValueError('every independent reset must verify its requested pressure')
    floor = design.FAMILIES[family].baseline
    return dict(resets=RESETS, raw_losses=sum(payout < floor for _, payout, _, _ in evidence),
                interactions=sum(length for _, _, length, _ in evidence), normalized_gain=score['gain'])


def diagnose(identity, signed, serialized, incident):
    family, edited, draw = identity
    policy = incident['arm']
    world = design.panel.Episodes(family, edited, 0, f'loss-scope-menu:{family}:{draw}')
    try:
        modes = world.pressure_capability().catalogue.names
    finally:
        world.close()
    findings, summarize = [], terminal.summarize

    def capture(task, law, seed, history, change, clocks):
        rules = terminal.live_at(history['timeline'], incident['episode_clock'])
        if not rules:
            raise ValueError('the verified operating incident requires the active controller')
        tag, variant, payload = rules[0][0]
        if tag != design.learner.live.TAG or variant != design.learner.MODE or not payload[-1]:
            raise ValueError('require the local-reference policy that was operating at the incident')
        original = summarize(task, law, seed, history, change, clocks)
        for response in ('stationary', edited):
            stream = f'{seed}:fixed-incident-pressure:{response}'
            for mode in modes:
                findings.append(dict(
                    family=family, draw=draw, edited_law=edited, assessed_law=response, arm=policy, mode=mode,
                    source_sha256=sha256(serialized).hexdigest(), **assess(task, response, stream, rules, mode)))
        return original

    with patch.object(terminal, 'summarize', capture):
        header, trace = design.learner.collect(identity, policy, design.NAMESPACE)
    expected = {key: value for key, value in signed.items() if key != 'arms'}
    if paths.canonical(header) != paths.canonical(expected) or paths.canonical(trace) != paths.canonical(signed['arms'][policy]):
        raise ValueError('the incident assessment must reproduce the registered operating controller')
    return findings


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cases = audit.cases(args.source, design)
    findings = []
    for record in read_json(INCIDENTS):
        identity = record['family'], record['law'], record['draw']
        signed, serialized = cases[identity]
        if sha256(serialized).hexdigest() != record['signed_sha256']:
            raise ValueError('the pressure diagnosis must start from the authenticated incident')
        for incident in record['losses']:
            findings.extend(diagnose(identity, signed, serialized, incident))
    write_csv(args.output, findings)

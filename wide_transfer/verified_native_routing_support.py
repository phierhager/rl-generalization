"""Reconstruct signed routing learning and measure support of the fitted final controller."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import write_csv
from wide_transfer import approval_freshness_attribution as freshness
from wide_transfer import live_checked_state_scope_transfer_external as design
from wide_transfer import live_checked_state_scope_transfer_external_tasks as task
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.lease_retention_tasks import DRIVE
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.scope_monitor_tasks import KEEP, REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials

study = design.study
CORE = study.learner.live
ARM = study.PRIMARY
SOURCE = 'group_stage_scout', 'repeated_group_stage_fit'
LAWS = 'stationary', 'dynamics', 'observation', 'actions', 'objective'
ASSESS = 16


def signature(row):
    return sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def decisions(trial, law):
    words, commands = trial
    size, edges, _ = task.routing_catalogue()
    previous, previous_action = None, None
    for age, (word, command) in enumerate(zip(words[:-1], commands, strict=True)):
        if command in (*task.COMMANDS, KEEP):
            public = task.NativeCongestionRouting.decode_observation(word) if law == 'observation' else word
            profile, node = divmod(public, size)
            routes = edges.get((node, profile, law == 'dynamics'), ())
            if len(routes) > 1:
                effective = DRIVE[command == SECURE] if law == 'actions' and command in DRIVE else command
                edge, _ = routes[-1] if effective == REVERSE else routes[0]
                credit = effective in task.COMMANDS
                choices = tuple(action for action, _ in routes)
                yield (age // task.ROUTING_STEPS, (word, command), (previous, word, previous_action, command),
                       (profile, node, edge, credit), (profile, choices, edge, credit))
        previous, previous_action = word, command


def support(episodes):
    raw, history, timed, native, timed_paths, native_paths = (set() for _ in range(6))
    for tape, law in episodes:
        runs = {}
        for journey, one, two, three, four in decisions(tape, law):
            raw.add(one)
            history.add(two)
            timed.add(three)
            native.add(four)
            runs.setdefault(journey, []).append((three, four))
        for run in runs.values():
            left, right = zip(*run, strict=True)
            timed_paths.add(left)
            native_paths.add(right)
    return raw, history, timed, native, timed_paths, native_paths


def departures(tape, law, recorded):
    raw, history, timed, native, timed_paths, native_paths = recorded
    sequence = tuple(decisions(tape, law))
    runs = {}
    for journey, _, _, stamp, effect in sequence:
        runs.setdefault(journey, []).append((stamp, effect))
    paths = [tuple(zip(*run, strict=True)) for run in runs.values()]
    return dict(branches=len(sequence), journeys=len(runs), unseen_raw=sum(one not in raw for _, one, _, _, _ in sequence),
                unseen_history=sum(two not in history for _, _, two, _, _ in sequence),
                unseen_effects=sum(three not in timed for _, _, _, three, _ in sequence),
                unseen_native_actions=sum(four not in native for _, _, _, _, four in sequence),
                unseen_journeys=sum(left not in timed_paths for left, _ in paths),
                unseen_native_journeys=sum(right not in native_paths for _, right in paths))


def replay(expected):
    identity = (expected['family'], expected['law'], expected['draw'])
    family, law, draw = identity
    scout, offers, approvals = [], [], []
    sample = CORE.evidence.Trials.sample
    source_columns = set(SOURCE)

    def record(instance, actor, stage):
        before = instance.world.spent
        item = sample(instance, actor, stage)
        if item is not None:
            episode = before, instance.world.spent, CORE.evidence.words_and_commands(item[0], include_terminal=True)
            offers.append(episode)
            if stage in source_columns:
                scout.append(episode)
        return item

    class Attempt(study.Attempt):
        def admitted(self, active, proposal, proof, ordinary, floor):
            super().admitted(active, proposal, proof, ordinary, floor)
            approvals.append(proposal[2])

    with patch.object(CORE.evidence.Trials, 'sample', record), patch.object(study, 'Attempt', Attempt):
        header, trace = study.collect(design, identity, study.PRIMARY)
    original_header = {key: value for key, value in expected.items() if key != 'arms'}
    if header != original_header or signature(trace) != signature(expected['arms'][ARM]):
        raise ValueError('the routing training actions require a byte-exact authenticated trace')
    accepted = [trial for trial in trace['trials'] if trial['approval']]
    if len(accepted) != len(approvals):
        raise ValueError('a released routing policy must have a matching admission record')
    if not trace['scores']['final']['active']:
        return dict(law=law, draw=draw, active=False, signed_trace=signature(trace))
    eligible = [(trial['finish'], index, trial) for index, trial in enumerate(accepted) if trial['finish'] <= header['clocks']['final']]
    finished, index, admission = max(eligible)
    relevant = [(start, finish, tape) for start, finish, tape in scout if finish <= finished]
    if not relevant:
        raise ValueError('an admitted routing policy must have recorded scout and fitting actions')
    captured = [(start, finish, tape) for start, finish, tape in offers if finish <= finished]
    current_offer = [(tape, law) for start, _, tape in captured if start >= header['switch'] or law == 'stationary']
    current = [(tape, law) for start, _, tape in relevant if start >= header['switch'] or law == 'stationary']
    latest = [(tape, law if start >= header['switch'] else 'stationary')
              for start, finish, tape in relevant if start >= admission['start'] and finish <= finished
              and (start >= header['switch'] or finish <= ordinary_boundary(header, law))]
    all_source = [(tape, law if law == 'stationary' or start >= header['switch'] else 'stationary')
                  for start, finish, tape in relevant if start >= header['switch'] or finish <= ordinary_boundary(header, law)]
    observed_offers = [(tape, law if law == 'stationary' or start >= header['switch'] else 'stationary')
                       for start, finish, tape in captured
                       if start >= header['switch'] or finish <= ordinary_boundary(header, law)]
    banks = dict(current=support(current), latest=support(latest), all_source=support(all_source),
                 current_offer=support(current_offer), recorded_offer=support(observed_offers))
    world = design.Episodes(family, law, 0, f'diagnostic-frozen-native-support-dec20:{law}:{draw}')
    results, gains = {key:[] for key in banks}, []
    try:
        reader = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        reference = DeadlineController(design.reference(world))
        cap = world.pressure_capability()
        deployed = study.restore(CORE.boundary.PORTFOLIO_RESTORE, reference, world.interface.horizon,
                                 approvals[index], evidence=True)
        for _ in range(ASSESS):
            trial, payout, _, valid = authenticated_reset(world, reader, deployed, cap.catalogue.ordinary,
                                                           world.baseline, lambda _: world.raw)
            if not valid or payout < world.baseline:
                raise ValueError('protected nominal routing must retain its signed ordinary floor')
            tape = CORE.evidence.words_and_commands(trial, include_terminal=True)
            gains.append((payout - world.baseline) / (design.ceiling(family, law) - world.baseline))
            for key, seen in banks.items():
                results[key].append(departures(tape, law, seen))
    finally:
        world.close()
    return dict(law=law, draw=draw, active=True, signed_trace=signature(trace), fit_resets=len(relevant),
                current_fit_resets=len(current), latest_fit_resets=len(latest),
                current_offer_resets=len(current_offer), recorded_offer_resets=len(observed_offers),
                signed_gain=trace['scores']['final']['gain'], reassessed_gain=mean(gains), assessments=ASSESS,
                **{f'{key}_{field}':sum(row[field] for row in observed)
                   for key, observed in results.items() for field in observed[0]})


def ordinary_boundary(header, law):
    return float('inf') if law == 'stationary' else header['switch']


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--verified-report', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--smoke', action='store_true')
    args = cli.parse_args()
    cases = [row for row in freshness.verified_rows(design,args.verified_report)
             if row['family']==task.ROUTING and row['law'] in LAWS and row['draw'] in study.DRAWS[:8]]
    if len(cases) != 40:
        raise ValueError('the diagnostic requires the first eight authenticated identities per routing law')
    with ProcessPoolExecutor(max_workers=5) as pool:
        write_csv(args.output, list(pool.map(replay, cases[:1] if args.smoke else cases)))

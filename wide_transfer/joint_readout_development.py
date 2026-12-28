"""Measure whether jointly assigned commands unlock usable evidence."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_csv, write_json
from online_study.__main__ import compressed_records, read_records
from wide_transfer import acquired_readout_roles as readout
from wide_transfer import joint_readout_survey as survey
from wide_transfer import renewal_readout_panel as tasks
from wide_transfer import renewal_readout_tasks as simulator
from wide_transfer import repeated_readout_evidence as repeated
from wide_transfer.decision_guard import EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.exploration_gate_development import permits_exploration
from wide_transfer.persistent_event_feedback import readings
from wide_transfer.reset_receipt_development import authenticated_reset
from wide_transfer.reset_role_evaluation import paired_lower
from wide_transfer.study import upper_binomial
from wide_transfer.transport_learner import CheckedTrials, EnvelopeBreach
from wide_transfer.verify import ROOT


NAMESPACE = 'jointly-acquired-protected-observations'
DRAWS, ENGINEERING = tuple(range(1929000, 1929128)), 1929999
SHARDS = 8
PASSIVE, SURVEY, VALIDATION, ASSESSMENT = 24, 192, 12, 24
BETWEEN_STAGES = 2
MAX_PROBE_RESETS = BETWEEN_STAGES*SURVEY + 4*(4+8)*VALIDATION
ARMS = 'single', 'joint', 'context_joint'
CASES = tuple((family, law) for family, edit in tasks.NOMINATIONS.items() for law in ('stationary', edit))
ARTIFACT = 'joint-readout'
LOCK = ROOT/'wide_transfer/joint-readout-development-lock.json'
SOURCES = ('WIDE_TRANSFER_JOINT_READOUT_DEVELOPMENT.md',
           '.github/workflows/wide-transfer-joint-readout-development.yml',
           'wide_transfer/joint_readout_development.py', 'wide_transfer/joint_readout_survey.py')


def manifest():
    return dict(predecessor=tasks.lock(), sources={name: file_hash(ROOT/name) for name in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the protected acquisition comparison differs from its registered inputs')
    return file_hash(LOCK)


class ProtectedStream:
    def __init__(self, family, law, seed):
        self.world = tasks.Episodes(family, law, 0, seed)
        self.reference = DeadlineController(tasks.reference(self.world))
        self.reader = CheckedTrials(EvidenceEpisodes(self.world, self.world.read_before_action))
        self.capability = self.world.pressure_capability()
        self.charges = Counter()
        self.rejected = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.world.close()

    def sample(self, policy):
        world = self.world
        if self.rejected or not permits_exploration(world.interface, world.baseline):
            raise ValueError('protected probes require a checked floor and a live reset stream')
        start = world.spent
        try:
            episode, raw, charge, verified = authenticated_reset(world, self.reader, policy,
                                                                  self.capability.catalogue.ordinary, world.baseline,
                                                                  lambda trace: tasks.raw_return(world, trace))
        except EnvelopeBreach:
            self.charges.update(resets=1, interactions=world.spent-start, rejected=1)
            self.rejected = True
            return None, 0., False
        paid_loss = episode.returned < world.baseline
        self.rejected = not verified or paid_loss or raw < world.baseline
        self.charges.update(resets=1, interactions=charge, rejected=int(not verified),
                            paid_losses=int(paid_loss), raw_losses=int(raw < world.baseline))
        return episode, (raw-world.baseline)/(world.task.ceiling-world.baseline), not self.rejected


def discover_arm(family, law, seed, passive, all_cues, age, kinds, arm):
    marker_at, markers = age, kinds if arm == ARMS[2] and kinds else (None,)
    programs = {marker: {} for marker in markers}
    observed = {marker: frozenset(token for path in passive for token in path) for marker in markers}
    last_reading = dict.fromkeys(markers, -1)
    receipts, ledger = [], Counter()
    if not all_cues:
        return marker_at, programs, receipts, dict(ledger)
    cutoff = max(age, -1)
    prelude = {token for path in passive for token in path[:cutoff+1]}
    cues = tuple(cue for cue in all_cues if cue not in prelude)
    if not cues:
        return marker_at, programs, receipts, dict(ledger)

    for stage in range(BETWEEN_STAGES):
        stamp = f'{seed}:stage:{stage}'
        with ProtectedStream(family, law, f'{stamp}:screen') as training:
            menu = tuple(command for command in training.capability.allowed_commands
                         if command != training.world.interface.fallback)
            rows = []
            for assignment in survey.assignments(cues, menu, SURVEY, 1 if arm == ARMS[0] else 2, stamp):
                plans = {marker: assignment | preset for marker, preset in programs.items()}
                actor = survey.CueCommands(training.reference, {}, marker_at, by_marker=plans)
                episode, _, safe = training.sample(DeadlineController(actor))
                if not safe:
                    ledger.update(training.charges)
                    return marker_at, {}, receipts, dict(ledger)
                path = readings(episode)
                marker = path[marker_at] if markers != (None,) else None
                if marker not in programs:
                    rows.append(survey.Trial({}, path))
                else:
                    free = {cue: command for cue, command in assignment.items() if cue not in programs[marker]}
                    rows.append(survey.record(episode, training.reference, free, marker_at))
            ledger.update(training.charges)
        for marker_index, marker in enumerate(markers):
            free = tuple(cue for cue in cues if cue not in programs[marker])
            candidate_sizes = (1,) if arm == ARMS[0] else (1, 2)
            context = marker_at, marker
            after = last_reading[marker]-2
            candidates = tuple(offer for size in candidate_sizes for offer in survey.screen(
                rows, free, menu, observed[marker], context, size, after))
            if stage and programs[marker] and arm != ARMS[0]:
                candidates += survey.witnessed_bundles(rows, observed[marker], context, after)
            if not candidates:
                continue
            offer = min(candidates, key=lambda candidate: (candidate.age//4, -candidate.lift,
                                                           len(candidate.commands), candidate.age, candidate.commands,
                                                           candidate.token))
            symbols = survey.related_symbols(rows, offer, observed[marker], context)
            with ProtectedStream(family, law, f'{stamp}:validate:{marker_index}') as check:
                counts, tokens, stopped = survey.validation(check.sample, check.reference, programs[marker], offer,
                                                            symbols, context, VALIDATION, stamp)
                ledger.update(check.charges)
            valid = survey.accepted(counts)
            receipts.append(dict(stage=stage, marker=marker, **asdict(offer), symbols=symbols,
                                 counts=counts, accepted=valid))
            if stopped:
                return marker_at, {}, receipts, dict(ledger)
            if valid:
                programs[marker].update(offer.commands)
                observed[marker] |= tokens
                last_reading[marker] = offer.age
    return marker_at, programs, receipts, dict(ledger)


def assess(family, law, seed, marker_at, programs, receipts, previous_loss):
    checks = []
    with ProtectedStream(family, law, f'{seed}:independent-assessment') as stream:
        active = bool(any(programs.values())) and not previous_loss
        policy = survey.CueCommands(stream.reference, {}, marker_at, by_marker=programs if active else {})
        for _ in range(ASSESSMENT):
            episode, payoff, safe = stream.sample(DeadlineController(policy))
            if not safe:
                break
            history = readings(episode)
            early = family != tasks.NATIVE and any(token in range(simulator.REPORT[0], simulator.REPORT[0]+4)
                                                   for token in history)
            late = family != tasks.NATIVE and any(token in range(simulator.REPORT[1], simulator.REPORT[1]+4)
                                                  for token in history)
            marker = history[marker_at] if marker_at >= 0 and marker_at < len(history) else None
            repeats = sum(record['accepted'] and record['marker'] in (None, marker)
                          and not set(record['symbols']).isdisjoint(history)
                          for record in receipts) if active else 0
            checks.append(dict(early=early, late=late, gain=payoff, repeats=repeats))
        charges = dict(stream.charges)
    # The reserve uses the reference after withdrawal and gives no evidence credit.
    checks.extend(dict(early=False, late=False, gain=0., repeats=0) for _ in range(ASSESSMENT-len(checks)))
    return checks, charges


def evaluate(family, law, draw):
    seed = f'{NAMESPACE}:{family}:{law}:{draw}'
    with ProtectedStream(family, law, f'{seed}:passive') as passive:
        paths = []
        for _ in range(PASSIVE):
            episode, _, safe = passive.sample(DeadlineController(survey.CueCommands(passive.reference, {}, -1)))
            if not safe:
                break
            paths.append(readings(episode))
        initial = dict(passive.charges)
    if len(paths) == PASSIVE:
        with patch.object(readout, 'MAX_CUES', 8):
            cues, _ = repeated.cue_candidates(paths)
        age, kinds = survey.pretreatment_marker(paths)
    else:
        cues, age, kinds = (), -1, ()
    arms = {}
    for arm in ARMS:
        marker, programs, receipts, costs = discover_arm(family, law, seed, paths, cues, age, kinds, arm)
        losses = sum(stage.get(key, 0) for stage in (initial, costs) for key in ('rejected', 'paid_losses', 'raw_losses'))
        checks, assessment = assess(family, law, seed, marker, programs, receipts, losses)
        arms[arm] = dict(programs=[(marker, sorted(plan.items())) for marker, plan in programs.items()],
                         receipts=receipts, probe=costs, assessment=assessment, observed=checks)
    return dict(family=family, law=law, draw=draw, cues=cues, split=(age, kinds), passive=initial, arms=arms)


def roster(family, shard, engineering=False):
    if not 0 <= shard < SHARDS or engineering and shard:
        raise ValueError('unregistered protected acquisition shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return tuple((a, law, draw) for a, law in CASES if a == family for draw in draws)


def generate(family, shard, output, engineering=False):
    signature = lock()
    identities = roster(family, shard, engineering)
    if not identities:
        raise ValueError('unregistered acquisition family')
    output.mkdir(parents=True, exist_ok=True)
    stem = output/f'{family}-{shard}'
    records = stem.with_suffix('.jsonl.gz')
    with compressed_records(records) as emit:
        for identity in identities:
            row = evaluate(*identity)
            validate_source(row)
            emit(row)
    write_json(stem.with_suffix('.json'), dict(lock=signature, sha256=file_hash(records), rows=len(identities)))


def validate_source(row):
    if set(row['arms']) != set(ARMS) or not 1 <= row['passive']['resets'] <= PASSIVE:
        raise ValueError('the common passive survey or its matched arms are missing')
    cap = tasks.FAMILIES[row['family']].horizon+1
    for arm in row['arms'].values():
        probe, assess = arm['probe'], arm['assessment']
        limits = ((probe, MAX_PROBE_RESETS), (assess, ASSESSMENT), (row['passive'], PASSIVE))
        if len(arm['observed']) != ASSESSMENT or any(
            stage.get('resets', 0) > limit or stage.get('interactions', 0) > cap*stage.get('resets', 0)
            for stage, limit in limits
        ):
            raise ValueError('a protected interaction or assessment reserve crossed its registered budget')
        for receipt in arm['receipts']:
            if receipt['accepted'] != survey.accepted(receipt['counts']):
                raise ValueError('a program did not pass its registered omission rule')


def verified_rows(source):
    signature, gathered, receipts = lock(), {}, []
    for family, shard in product(tasks.NOMINATIONS, range(SHARDS)):
        suffix = f'{family}-{shard}'
        record_path, = source.rglob(suffix+'.jsonl.gz')
        receipt_path, = source.rglob(suffix+'.json')
        receipt = read_json(receipt_path)
        identities = roster(family, shard)
        if receipt != dict(lock=signature, sha256=file_hash(record_path), rows=len(identities)):
            raise ValueError(f'missing registration provenance in {suffix}')
        rows = list(read_records(record_path))
        if [tuple(row[k] for k in ('family', 'law', 'draw')) for row in rows] != list(identities):
            raise ValueError(f'unregistered draw order in {suffix}')
        for row in rows:
            validate_source(row)
        gathered.update(zip(identities, rows, strict=True))
        receipts.append(dict(family=family, shard=shard, **receipt))
    return gathered, receipts


def summarize(gathered):
    rows, comparisons = [], []
    contrasts = sum(family != tasks.NATIVE for family, _ in CASES)*2
    for family, law in CASES:
        records = [gathered[family, law, draw] for draw in DRAWS]
        values = {}
        for arm in ARMS:
            evidence = [case['arms'][arm] for case in records]
            values[arm] = [mean(check['late'] for check in row['observed']) for row in evidence]
            proposed = sum(bool(row['receipts']) for row in evidence)
            validated = sum(any(r['accepted'] for r in row['receipts']) for row in evidence)
            losses = sum(any(stage.get(key, 0) for stage in (record['passive'], row['probe'], row['assessment'])
                             for key in ('rejected', 'paid_losses', 'raw_losses'))
                         for record, row in zip(records, evidence, strict=True))
            rows.append(dict(family=family, law=law, arm=arm, draws=len(evidence),
                             cue_draws=sum(bool(case['cues']) for case in records),
                             marker_draws=sum(bool(case['split'][1]) for case in records),
                             proposed=proposed, validated=validated,
                             validated_given_proposed=validated/proposed if proposed else None,
                             later_round=sum(any(r['accepted'] and r['stage'] > 0 for r in row['receipts'])
                                             for row in evidence),
                             pair_needed=sum(any(r['accepted'] and len(r['commands']) == 2 for r in row['receipts'])
                                             for row in evidence),
                             triple_needed=sum(any(r['accepted'] and len(r['commands']) == 3 for r in row['receipts'])
                                               for row in evidence),
                             evidence_recurrence=mean(check['repeats'] for row in evidence for check in row['observed']),
                             early=mean(check['early'] for row in evidence for check in row['observed']),
                             late=mean(values[arm]), gain=mean(check['gain'] for row in evidence for check in row['observed']),
                             probe_interactions=mean(record['passive']['interactions'] + row['probe'].get('interactions', 0)
                                                     for record, row in zip(records, evidence, strict=True)),
                             failed_draws=losses, failure_upper=upper_binomial(losses, len(evidence), .05/(len(CASES)*len(ARMS)))))
        if family == tasks.NATIVE:
            continue
        for stronger, control in ((ARMS[1], ARMS[0]), (ARMS[2], ARMS[1])):
            diffs = [a-b for a, b in zip(values[stronger], values[control], strict=True)]
            lower = paired_lower(diffs, .05/contrasts)
            comparisons.append(dict(family=family, law=law, comparison=f'{stronger}-vs-{control}',
                                    difference=mean(diffs), lower=lower, passed=lower >= .10))
    return rows, comparisons


def report(source, output):
    gathered, receipts = verified_rows(source)
    rows, contrasts = summarize(gathered)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/'cells.csv', rows)
    write_csv(output/'comparisons.csv', contrasts)
    write_csv(output/'source-receipts.csv', receipts)
    passes = [r for r in contrasts if r['passed']]
    joint = {r['family'] for r in passes if r['comparison'] == 'joint-vs-single'}
    context = {r['family'] for r in passes if r['comparison'] == 'context_joint-vs-joint'}
    safety = all(r['failure_upper'] <= .05 for r in rows)
    write_json(output/'verdict.json', dict(source_lock=lock(), draws=len(gathered), contrasts=len(contrasts),
                                         passes=len(passes), cross_family_joint=len(joint) == 2,
                                         stochastic_context=tasks.MEMORY_FAMILY in context,
                                         protected_mechanism=safety))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='mode', required=True)
    source = commands.add_parser('generate')
    source.add_argument('--family', choices=tasks.NOMINATIONS, required=True)
    source.add_argument('--shard', type=int, required=True)
    source.add_argument('--engineering', action='store_true')
    source.add_argument('--output', type=Path, required=True)
    assembly = commands.add_parser('report')
    assembly.add_argument('--source', type=Path, required=True)
    assembly.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'generate':
        generate(args.family, args.shard, args.output, args.engineering)
    else:
        report(args.source, args.output)

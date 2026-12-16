"""Measure proposal and scope losses on disclosed cue-role repair draws."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

from confirmatory.study import write_csv
from wide_transfer import feedback_role_panel as design
from wide_transfer.core import episode
from wide_transfer.decision_guard import DecisionGuard, EvidenceEpisodes
from wide_transfer.envelope_learner import DeadlineController
from wide_transfer.event_timed_repair import MINIMUM_OCCURRENCES, event_program
from wide_transfer.feedback_composition import MIN_GAIN, MIN_MATCHES, append, compile_program, cutoff, followup_program, predecessor
from wide_transfer.feedback_role_guard import ARMS, guarded_policy
from wide_transfer.feedback_role_panel import feedback_program
from wide_transfer.feedback_role_study import roster
from wide_transfer.guarded_transfer import OPERATIONAL
from wide_transfer.monitored_composition_evaluation import live_at
from wide_transfer.monitored_stage_counts import verified_shard
from wide_transfer.scope_monitor_tasks import REVERSE, SECURE
from wide_transfer.transport_learner import CheckedTrials


LAWS = ('dynamics', 'misdirected')
RESETS = 32


def replaced(world, program, mode):
    if mode == 'unscoped':
        return program
    known = feedback_program(world)
    parent = predecessor(known if mode in ('witness_parent', 'witness_both') else program)
    followup = known if mode in ('witness_feedback', 'witness_both') else program
    if not followup_program(followup):
        return parent
    rules = followup[1][-1]
    return append(parent, max(cutoff(parent), followup[1][-2]), rules)


def assessment(family, law, seed, plan, mode):
    world = design.Episodes(family, law, 0, seed)
    horizon = world.interface.horizon
    try:
        ref = DeadlineController(design.reference(world))
        if mode == 'fitted':
            policy = guarded_policy(ref, plan, horizon)
        else:
            proposed = compile_program(ref, replaced(world, plan[0], mode), horizon)
            policy = DeadlineController(DecisionGuard(proposed, proposed, horizon, {}, True))
        original_step = world.step
        increments, raw, early_exits, feedback_exits = [], [], 0, 0
        components = ([], [], [])

        def observe(action):
            before, age = world.task.value, world.task.age
            deferred = any(due == age for due, _, _ in world.task.pending)
            outcome = original_step(action)
            stage = 2 if deferred else 0 if age < world.task.slots[1] else 1
            increments.append((stage, world.task.value - before))
            return outcome

        world.step = observe
        protected = CheckedTrials(EvidenceEpisodes(world, world.read_before_action))
        for _ in range(RESETS):
            increments.clear()
            trial = episode(protected, world.spent + horizon + 1, policy)
            value = world.raw
            raw.append(value)
            if value >= world.baseline:
                if abs(sum(delta for _, delta in increments) - (value - world.baseline)) > 1e-10:
                    raise ValueError('the recorded credits do not reproduce the protected return')
                for stage, values in enumerate(components):
                    values.append(sum(delta for group, delta in increments if group == stage))
            else:
                for values in components:
                    values.append(0.)
            withheld = policy.base.withdrawal(trial)
            if withheld is not None:
                age = horizon - withheld[0]
                feedback_exits += age in world.task.feedback_times
                early_exits += age not in world.task.feedback_times
        if world.blocked or not all(0 <= value <= design.ceiling(family, law) for value in raw):
            raise ValueError('the diagnostic left the verified task interface')
        return dict(gain=mean(raw) - world.baseline, first_harm=raw[0] < world.baseline,
                    raw_losses=sum(value < world.baseline for value in raw), early_credit=mean(components[0]),
                    event_credit=mean(components[1]), feedback_credit=mean(components[2]),
                    early_withheld=early_exits / RESETS, feedback_withheld=feedback_exits / RESETS)
    finally:
        world.close()


def examine(row):
    family, law, draw = row['family'], row['regime'], row['draw']
    outcome = row['arms'][ARMS[1]]
    repair = outcome['repair']
    active = live_at(outcome['timeline'], row['clocks'][1])
    repaired = repair is not None and row['switch'] <= repair['start'] <= repair['finish'] <= row['clocks'][1]
    if not repaired or active is None or active != live_at(outcome['timeline'], repair['finish']):
        return dict(family=family, regime=law, draw=draw, active=False)
    seed = f'role-quality:{family}:{law}:{draw}'
    width = row['ceiling'] - row['baseline']['value']
    modes = ('fitted', 'unscoped')
    if law == 'dynamics':
        modes += ('witness_parent', 'witness_feedback', 'witness_both')
    data = dict(family=family, regime=law, draw=draw, active=True)
    for mode in modes:
        result = assessment(family, law, seed, active, mode)
        data[f'{mode}_share'] = result['gain'] * OPERATIONAL / width
        data.update({f'{mode}_{name}': value for name, value in result.items()})
    return data


def source_cases(directory, count):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for index in range(count):
            filename = directory / f'{family}-{index}.jsonl.gz'
            expected = set(roster(design, family, index))
            _, rows = verified_shard(filename, seal)
            for row in rows:
                identity = row['family'], row['regime'], row['draw']
                expected.remove(identity)
                if identity[1] in LAWS and identity[2] == design.DRAWS[index]:
                    yield row
            if expected:
                raise ValueError('the diagnostic needs the original complete roster')


def summaries(rows):
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        for law in LAWS:
            group = [row for row in rows if row['family'] == family and row['regime'] == law]
            selected = [row for row in group if row['active']]
            row = dict(family=family, regime=law, draws=len(group), active=len(selected))
            if selected:
                for key in ('fitted_share', 'unscoped_share', 'fitted_early_credit', 'unscoped_early_credit',
                            'fitted_event_credit', 'unscoped_event_credit', 'fitted_feedback_credit',
                            'unscoped_feedback_credit', 'fitted_early_withheld', 'fitted_feedback_withheld'):
                    row[key] = mean(item[key] for item in selected)
                for key in ('fitted_first_harm', 'unscoped_first_harm', 'fitted_raw_losses', 'unscoped_raw_losses'):
                    row[key] = sum(item[key] for item in selected)
                if law == 'dynamics':
                    for mode in ('witness_parent', 'witness_feedback', 'witness_both'):
                        row[f'{mode}_share'] = mean(item[f'{mode}_share'] for item in selected)
                        row[f'{mode}_raw_losses'] = sum(item[f'{mode}_raw_losses'] for item in selected)
            yield row


def proposal_coverage(directory):
    seal = design.lock()
    for family, spec in design.FAMILIES.items():
        if not spec.qualified:
            continue
        task = design.MECHANISMS[family]
        target = 'enter', task.marker + 1
        expected = dict(zip(task.feedback_tokens, (SECURE, REVERSE), strict=True))
        counts = {key: Counter() for key in ('fit', 'active')}
        for shard in range(design.SHARDS[family]):
            _, rows = verified_shard(directory / f'{family}-{shard}.jsonl.gz', seal)
            pending = set(roster(design, family, shard))
            for row in rows:
                pending.remove((row['family'], row['regime'], row['draw']))
                if row['regime'] != 'dynamics':
                    continue
                record = row['arms'][ARMS[1]]
                repair = record['repair']
                if repair is None or repair['start'] < row['switch']:
                    continue
                active = live_at(record['timeline'], row['clocks'][1]) is not None
                data = repair['event_evidence']
                patterns = [tuple(item) for item in data['patterns']] if data is not None else []
                parent, candidate = repair['parent'], repair['candidate']
                event = event_program(parent)
                feedback = repair['feedback']
                if feedback is not None:
                    options = [tuple(option) for option in feedback['options']]
                    matching = [options.index((cue, command)) + 1 for cue, command in expected.items()
                                if (cue, command) in options]
                    estimates = feedback['estimates']
                    supported = len(matching) == len(expected) and all(estimates['exposures'][i] >= MIN_MATCHES for i in matching)
                    eligible = supported and all(estimates['minima'][i] >= spec.baseline and estimates['gains'][i] > MIN_GAIN
                                                for i in matching)
                for cohort in (('fit', 'active') if active else ('fit',)):
                    group = counts[cohort]
                    group['cases'] += 1
                    group['sampled_event_proposal'] += data is not None
                    group['fixed_marker_considered'] += target in patterns
                    group['fixed_marker_three_interventions'] += (target in patterns and
                        data['estimates']['exposures'][patterns.index(target)] >= MINIMUM_OCCURRENCES)
                    group['learned_event_parent'] += event
                    group['fixed_event_parent'] += event and tuple(parent[1][-2:]) == target
                    if feedback is not None:
                        group['both_feedback_cues_nominated'] += set(expected).issubset(feedback['cues'])
                        group['both_feedback_commands_supported'] += supported
                        group['both_feedback_commands_eligible'] += eligible
                        group['both_feedback_commands_selected'] += dict(feedback['corrections']) == expected
                    group['matched_both_feedback_rules'] += (followup_program(candidate)
                                                             and dict(candidate[1][-1]) == expected)
            if pending:
                raise ValueError('the event and cue selection audit requires complete original archives')
        yield from (dict(family=family, cohort=cohort, **observed) for cohort, observed in counts.items())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count', type=int, default=48)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--coverage', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.count <= 48:
        raise ValueError('select a positive count in the first strided block')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(examine, source_cases(args.source, args.count), chunksize=2))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / 'rows.csv', rows)
    write_csv(args.output / 'cells.csv', list(summaries(rows)))
    if args.coverage:
        write_csv(args.output / 'coverage.csv', list(proposal_coverage(args.source)))

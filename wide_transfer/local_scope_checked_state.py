"""Compare recurrence at raw readings with recurrence in a discovered public state."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import action_history_return_fit as memory
from wide_transfer import checked_cyclic_return as state_fit
from wide_transfer import checked_representation_local_guard as local_guard
from wide_transfer import live_action_history_scope_transfer_external as live
from wide_transfer import live_replicated_scope_transfer_external as panel
from wide_transfer import local_scope_action_history as previous
from wide_transfer import local_scope_first_assignment_credit as archive_checks
from wide_transfer import local_scope_observation_support as support
from wide_transfer.scope_monitor_tasks import KEEP


BASE = 'local-scope-checked-state'
LOCK = support.ROOT / f'wide_transfer/{BASE}-lock.json'
PHASE = (panel.tasks.TRACK, 'observation'), (panel.tasks.TRACK, 'dynamics')
CASES = (*PHASE, (support.design.tasks.CHANNEL, 'observation'), (panel.tasks.SNAP, 'dynamics'))
DRAWS, RESERVED = range(2320400, 2320656), 2320399
SHARDS, FIT, ASSESS = support.SHARDS, support.FIT, support.ASSESS
BASELINE, RAW, STATE = ARMS = 'action_history', 'checked_raw_guard', 'checked_state_guard'
MEASURES = ('identified', 'action_history', 'checked_raw_guard', 'checked_state_guard', 'state_over_raw',
            'state_over_history', 'novel_pairs', 'outside_raw_guard', 'latched_assessment')
DIFFERENCES = {'state_over_raw', 'state_over_history'}
TAIL = .05 / (2 * len(CASES) * len(MEASURES))
SOURCE_RECEIPT = 'wide_transfer/live-action-history-scope-transfer-external-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LOCAL_SCOPE_CHECKED_STATE.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/local_scope_checked_state.py',
    'wide_transfer/local_scope_action_history.py',
    'wide_transfer/local_scope_observation_support.py',
    'wide_transfer/local_scope_first_assignment_credit.py',
    'wide_transfer/checked_representation_local_guard.py',
    'wide_transfer/checked_representation_teacher_capacity_development.py',
    'wide_transfer/action_history_return_fit.py',
    'wide_transfer/checked_cyclic_return.py',
    'wide_transfer/checked_cyclic_readout.py',
    'wide_transfer/live_replicated_scope_transfer_external_tasks.py',
    'wide_transfer/live_local_scope_transfer_external_tasks.py',
    'wide_transfer/verify_local_scope_observation_support.py',
    'wide_transfer/guarded-native-requirements.txt',
    'online_split_audit.py',
    'wide_transfer/checked-cyclic-scope-disclosed-engineering.json',
    SOURCE_RECEIPT,
)


class CheckedScope:
    table, guards = {}, {}

    def __init__(self, fitted, reference, vocabulary):
        self.fitted, self.reference, self.vocabulary = fitted, reference, vocabulary
        self.representation, self.fallback = self, reference.fallback

    def start(self, observation):
        raw = memory.model.unwrap(observation)
        state = self.fitted.features.start(self.fitted.features.word(raw))
        return state, raw, self.reference.representation.start(observation)

    def advance(self, context, command, observation):
        previous, _, reference = context
        raw = memory.model.unwrap(observation)
        state = self.fitted.features.advance(previous, command, self.fitted.features.word(raw))
        return state, raw, self.reference.representation.advance(reference, command, observation)

    def action(self, context, remaining, abort=False):
        state, raw, reference = context
        if abort:
            return self.fallback
        direction = self.fitted.features.direction(state)
        admitted = self.vocabulary is None or raw in self.vocabulary
        if admitted and direction in self.fitted.choices:
            return self.fitted.command(direction)
        return self.reference.action(reference, remaining)

    def contradiction(self, context, command, outcome):
        if outcome.done:
            return False
        state, _, _ = context
        raw = memory.model.unwrap(outcome.observation)
        return state.valid and not self.fitted.features.advance(state, command, self.fitted.features.word(raw)).valid


def assessment(trials, actions_seen, known, allowed, floor, ceiling, features):
    steps, outside, unseen, latches = 0, 0, 0, 0
    for observations, pressed, _ in trials:
        state = features.start(features.word(observations[0])) if features else None
        for index, (word, command) in enumerate(zip(observations[:-1], pressed, strict=True)):
            steps += 1
            if command in allowed and command != KEEP:
                outside += word not in known
                unseen += (word, command) not in actions_seen
            if state is not None and state.valid and index + 1 < len(pressed):
                state = features.advance(state, command, features.word(observations[index + 1]))
        latches += state is not None and not state.valid
    if not steps or any(not floor <= reward <= ceiling for _, _, reward in trials):
        raise ValueError('the protected assessment must reconcile the registered return envelope')
    return dict(gain=mean((reward - floor) / (ceiling - floor) for _, _, reward in trials),
                outside_raw_guard=outside / steps, novel_pairs=unseen / steps, latched_assessment=latches / len(trials))


def measure(identity):
    family, law, draw = identity
    design = panel if family in panel.NOMINATIONS else support.design
    task = design.TASKS[family]
    seed = f'{BASE}:{family}:{law}:{draw}'

    def scout(_, commands, fallback):
        return support.exploration.Repeated(commands, fallback, f'{seed}:fit-actions')

    with patch.object(support.prior, 'panel', design):
        (episodes, commands, horizon), charge = support.prior.collect(family, law, f'{seed}:fit', FIT, scout)
        if charge != sum(len(pressed) + 1 for _, pressed, _ in episodes):
            raise ValueError('fit interaction charge must reconcile the original training episodes')
        public, weights = previous.action_capacity(episodes, commands, task, law, horizon, support.WIDTH, labels=False)
        candidate = state_fit.propose(episodes, commands, horizon)
        known = public.labels
        allowed = frozenset(commands)
        actions_seen = {(word, command) for observations, pressed, _ in episodes
                        for word, command in zip(observations[:-1], pressed, strict=True)}
        scores = {}
        for arm in ARMS:
            if arm != BASELINE and candidate is None:
                scores[arm] = dict(scores[BASELINE])
                continue

            def actor(world, available, fallback):
                if available != commands:
                    raise ValueError('assessment and fitting commands must match')
                reference = design.reference(world)
                if arm == BASELINE:
                    fitted = memory.ActionHistoryPolicy(public, weights, commands, fallback, memory.model.HISTORY)
                    return local_guard.Guard(fitted, reference, known, local=True)
                return CheckedScope(candidate, reference, known if arm == RAW else None)

            (trials, _, _), spent = support.prior.collect(family, law, f'{seed}:assessment', ASSESS, actor)
            if spent != sum(len(pressed) + 1 for _, pressed, _ in trials):
                raise ValueError('assessment charge must reconcile')
            features = candidate.features if arm != BASELINE else None
            scores[arm] = dict(assessment(trials, actions_seen, known, allowed, task.baseline, task.ceiling, features),
                               charge=spent)
    return dict(family=family, law=law, draw=draw, identified=candidate is not None,
                known_readings=len(known), fit_charge=charge,
                eligible_states=len(candidate.supported) if candidate is not None else 0, scores=scores)


def evaluate(identities, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure, identities))


def statistics(row):
    base, raw, state = (row['scores'][arm] for arm in ARMS)
    return dict(identified=float(row['identified']), action_history=base['gain'], checked_raw_guard=raw['gain'],
                checked_state_guard=state['gain'], state_over_raw=state['gain'] - raw['gain'],
                state_over_history=state['gain'] - base['gain'], novel_pairs=state['novel_pairs'],
                outside_raw_guard=state['outside_raw_guard'], latched_assessment=state['latched_assessment'])


def summarize(rows):
    results = []
    with patch.object(support, 'TAIL', TAIL):
        for family, law in CASES:
            group = [row for row in rows if (row['family'], row['law']) == (family, law)]
            if [row['draw'] for row in group] != list(DRAWS):
                raise ValueError('require the exact prospective cohort')
            observations = [statistics(row) for row in group]
            for name in MEASURES:
                result = support.interval([row[name] for row in observations], low=-1. if name in DIFFERENCES else 0.)
                results.append(dict(family=family, law=law, measure=name, draws=len(group), tail=TAIL,
                                    fit_charge=mean(row['fit_charge'] for row in group), **result))
    return results


def verdict(cells):
    cases = {}
    for family, law in CASES:
        lower = {row['measure']: row['lower'] for row in cells if (row['family'], row['law']) == (family, law)}
        upper = {row['measure']: row['upper'] for row in cells if (row['family'], row['law']) == (family, law)}
        cases[f'{family}/{law}'] = dict(identified=lower['identified'] >= .90, gain_90=lower[STATE] >= .90,
                                        lift_over_raw=lower['state_over_raw'] >= .10,
                                        novel_pairs=lower['novel_pairs'] >= .05, preserved=lower['state_over_history'] >= -.05,
                                        decline=upper['identified'] <= .05)
    phase = all(all(cases[f'{family}/{law}'][gate] for gate in
                    ('identified', 'gain_90', 'lift_over_raw', 'novel_pairs')) for family, law in PHASE)
    controls = all(cases[f'{family}/{law}']['preserved'] and cases[f'{family}/{law}']['decline']
                   for family, law in CASES if (family, law) not in PHASE)
    return dict(cases=cases, phase_semantic_frontier=phase, controls_declined_and_preserved=controls,
                passed=phase and controls)


def manifest(engineering, *, parent, prior_shards):
    previous_result = read_json(support.ROOT / SOURCE_RECEIPT)
    if (previous_result['registration'] != parent or previous_result['matched_draws'] != 30720
            or previous_result['shards'] != prior_shards
            or not previous_result['histories'] or previous_result['byte_exact'] != previous_result['histories']):
        raise ValueError('require the independently verified prior held-out workflow before registration')
    return dict(parent=parent, prior_report=previous_result['report_sha256'], cases=[list(case) for case in CASES],
                sources={path: file_hash(support.ROOT / path) for path in SOURCES}, first_draw=DRAWS.start,
                last_draw=DRAWS.stop - 1, reserved=RESERVED, shards=SHARDS, fit=FIT, assess=ASSESS,
                width=support.WIDTH, tail=TAIL, engineering=engineering)


def engineering(output, workers, register):
    rows = evaluate([(*case, RESERVED) for case in CASES], workers)
    if len(rows) != len(CASES) or not any(row['identified'] for row in rows):
        raise ValueError('engineering must exercise the learned state candidate')
    write_json(output, rows)
    digest = file_hash(output)
    if register:
        write_json(LOCK, support.manifest(digest))
    elif digest != read_json(LOCK)['engineering']:
        raise ValueError('the hosted engineering histories differ from the signed fixture')


def registration():
    parent, prior_shards = live.lock(), len(live.matrix())
    return patch.multiple(support, BASE=BASE, CASES=CASES, DRAW_IDS=DRAWS, RESERVED=RESERVED, LOCK=LOCK,
                          evaluate=evaluate, engineering=engineering, summarize=summarize, verdict=verdict,
                          manifest=partial(manifest, parent=parent, prior_shards=prior_shards))


if __name__ == '__main__':
    with registration():
        if len(sys.argv) > 1 and sys.argv[1] == 'verify':
            with patch.object(archive_checks, 'BASE', BASE):
                archive_checks.verify_artifacts()
        else:
            support.main()

"""Compare observation features with executed-action history on protected draws."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import action_history_return_fit as memory
from wide_transfer import live_replicated_scope_transfer_external as external
from wide_transfer import local_scope_first_assignment_credit as previous
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_replicated_reading_support as expanded


BASE = 'local-scope-action-history'
LOCK = support.ROOT / f'wide_transfer/{BASE}-lock.json'
PHASE = external.tasks.TRACK, 'observation'
CASES = (support.NATIVE, (support.design.tasks.CHANNEL, 'observation'), PHASE)
DRAWS, RESERVED = range(2318600, 2318856), 2318599
SHARDS, FIT, ASSESS = support.SHARDS, support.FIT, support.ASSESS
MEASURES = ('reading_terminal', 'action_terminal', 'terminal_lift', 'reading_teacher', 'action_teacher',
            'teacher_lift', 'guarded_witness', 'teacher_minus_guarded_witness', 'full_witness')
TAIL = .05 / (2 * len(CASES) * len(MEASURES))
TREATMENT, TARGET, WITNESS_TARGET, MIN_TEACHER_LIFT, MIN_TERMINAL_LIFT, TOLERANCE = (
    'action_history', .80, .95, .10, .05, .05)
REFERENCES = 'wide_transfer/local-scope-first-assignment-credit-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LOCAL_SCOPE_ACTION_HISTORY.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/local_scope_action_history.py',
    'wide_transfer/action_history_return_fit.py',
    'wide_transfer/verify_local_scope_observation_support.py',
    REFERENCES,
)
prior = support.prior


def action_capacity(data, commands, task, law, horizon, vocabulary, *, labels):
    with patch.object(prior.model, 'LIMIT', vocabulary):
        retained = prior.model.public_features(data).labels
    additional = sorted(expanded.recurring_words(data).difference(retained))
    retained.update({word: len(retained) + index for index, word in enumerate(additional)})
    features = memory.ActionFeatures(prior.model.PublicFeatures(retained), commands)
    weights = (memory.teacher_weights(data, features, task, law, horizon) if labels
               else memory.terminal_weights(data, features, horizon))
    return features, weights


def measure(identity):
    family, law, draw = identity
    panel = external if (family, law) == PHASE else support.design
    original = prior.collect
    logs = {}

    def collect(task, regime, stream, count, actor):
        if stream.endswith(':fit'):
            key = task, regime, stream, count
            if key not in logs:
                logs[key] = original(task, regime, stream, count, actor)
            return logs[key]
        return original(task, regime, stream, count, actor)

    with (patch.object(support, 'design', panel),
          patch.multiple(prior, collect=collect, capacity=expanded.expanded_capacity)):
        control = support.measure(identity)
        with (patch.object(prior, 'capacity', action_capacity),
              patch.object(prior.live, 'CheckedPolicy', memory.ActionHistoryPolicy)):
            action_history = support.measure(identity)
    if (len(logs) != 1 or control['fit_charge'] != action_history['fit_charge']
            or control['vocabulary'] != action_history['vocabulary']
            or any(control[field][arm] != action_history[field][arm]
                   for arm in (support.GUARDED, support.WITNESS)
                   for field in ('gains', 'assessment_charge', 'positive_resets'))):
        raise ValueError('only the fitted representation may change under the shared guard and source log')
    return dict(family=family, law=law, draw=draw, reading_history=control, action_history=action_history)


def evaluate(identities, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure, identities))


def statistics(row):
    reading = row['reading_history']['gains']
    action = row[TREATMENT]['gains']
    return dict(reading_terminal=reading[support.TERMINAL], action_terminal=action[support.TERMINAL],
                terminal_lift=action[support.TERMINAL] - reading[support.TERMINAL],
                reading_teacher=reading[support.TAUGHT], action_teacher=action[support.TAUGHT],
                teacher_lift=action[support.TAUGHT] - reading[support.TAUGHT],
                guarded_witness=action[support.GUARDED],
                teacher_minus_guarded_witness=action[support.TAUGHT] - action[support.GUARDED],
                full_witness=action[support.WITNESS])


def summarize(rows):
    result = []
    with patch.object(support, 'TAIL', TAIL):
        for family, law in CASES:
            group = [row for row in rows if (row['family'], row['law']) == (family, law)]
            if [row['draw'] for row in group] != list(DRAWS):
                raise ValueError('require every registered draw once for each condition')
            estimates = [statistics(row) for row in group]
            readings = mean(len(row[TREATMENT]['vocabulary']) for row in group)
            fit_charge = mean(row[TREATMENT]['fit_charge'] for row in group)
            for name in MEASURES:
                low = -1. if name.endswith('_lift') or name == 'teacher_minus_guarded_witness' else 0.
                bounds = support.interval([estimate[name] for estimate in estimates], low=low)
                result.append(dict(family=family, law=law, measure=name, draws=len(group), tail=TAIL,
                                   retained_readings=readings, fit_charge=fit_charge, **bounds))
    return result


def verdict(cells):
    cases = {}
    for family, law in CASES:
        lower = {cell['measure']: cell['lower'] for cell in cells if cell['family'] == family}
        cases[family] = dict(law=law, teacher_lift_10=lower['teacher_lift'] >= MIN_TEACHER_LIFT,
                             teacher_near_guarded=lower['teacher_minus_guarded_witness'] >= -TOLERANCE,
                             teacher_80=lower['action_teacher'] >= TARGET,
                             terminal_lift_5=lower['terminal_lift'] >= MIN_TERMINAL_LIFT,
                             terminal_80=lower['action_terminal'] >= TARGET,
                             teacher_preserved=lower['teacher_lift'] >= -TOLERANCE,
                             terminal_preserved=lower['terminal_lift'] >= -TOLERANCE,
                             full_witness_95=lower['full_witness'] >= WITNESS_TARGET)
    phase = cases[PHASE[0]]
    preserved = all(gates['teacher_preserved'] and gates['terminal_preserved']
                    for family, gates in cases.items() if family != PHASE[0])
    recovered = phase['teacher_lift_10'] and phase['teacher_near_guarded']
    terminal = phase['terminal_lift_5'] and phase['terminal_80']
    return dict(cases=cases, phase_teacher_recovery=recovered, protected_terminal_target=terminal,
                controls_preserved=preserved, passed=recovered and terminal and preserved)


def manifest(engineering, *, parent):
    previous_report = read_json(support.ROOT / REFERENCES)
    if (previous_report['registration'] != parent or previous_report['draws'] != len(previous.DRAWS) * len(previous.CASES)
            or previous_report['byte_exact'] != len(previous.CASES) * (1 + 2 * previous.SHARDS)):
        raise ValueError('a verified first-assignment comparison must motivate this disclosed development')
    return dict(parent=parent, prior_report=previous_report['report_sha256'], cases=[list(case) for case in CASES],
                sources={path: file_hash(support.ROOT / path) for path in SOURCES},
                first_draw=DRAWS.start, last_draw=DRAWS.stop - 1, reserved=RESERVED,
                shards=SHARDS, fit=FIT, assess=ASSESS, engineering=engineering)


def engineering(output, workers, register):
    memory.engineering()
    rows = evaluate([(*case, RESERVED) for case in CASES], workers)
    if len(rows) != len(CASES) or not all(0. <= statistics(row)['action_teacher'] <= 1. for row in rows):
        raise ValueError('engineering requires the new fitted teacher on every reserved condition')
    write_json(output, rows)
    digest = file_hash(output)
    if register:
        write_json(LOCK, support.manifest(digest))
    elif digest != read_json(LOCK)['engineering']:
        raise ValueError('the hosted replay differs from the sealed engineering identity')


def registration():
    with previous.registration():
        parent = support.seal()
    return patch.multiple(support, BASE=BASE, CASES=CASES, DRAW_IDS=DRAWS, RESERVED=RESERVED, LOCK=LOCK,
                          evaluate=evaluate, engineering=engineering, summarize=summarize, verdict=verdict,
                          manifest=partial(manifest, parent=parent))


if __name__ == '__main__':
    with registration():
        if len(sys.argv) > 1 and sys.argv[1] == 'verify':
            with patch.object(previous, 'BASE', BASE):
                previous.verify_artifacts()
        else:
            support.main()

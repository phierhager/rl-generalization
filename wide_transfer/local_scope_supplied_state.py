"""Compare fitted history features with supplied public state under the same guard."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from statistics import mean
import sys
from unittest.mock import patch

from confirmatory.study import file_hash, read_json, write_json
from wide_transfer import live_replicated_scope_transfer_external as external
from wide_transfer import local_scope_action_history as previous
from wide_transfer import local_scope_first_assignment_credit as archive_checks
from wide_transfer import local_scope_observation_support as support
from wide_transfer import local_scope_replicated_reading_support as expanded
from wide_transfer import supplied_state_return_fit as supplied


BASE = 'local-scope-supplied-state'
LOCK = support.ROOT / f'wide_transfer/{BASE}-lock.json'
PHASE = previous.PHASE
CASES = (PHASE, (support.design.tasks.CHANNEL, 'observation'), (external.tasks.SNAP, 'dynamics'))
DRAWS, RESERVED = range(2319000, 2319256), 2318999
SHARDS, FIT, ASSESS = support.SHARDS, support.FIT, support.ASSESS
MEASURES = ('action_terminal', 'supplied_terminal', 'terminal_lift', 'action_teacher', 'supplied_teacher',
            'teacher_lift', 'guarded_witness', 'teacher_minus_witness', 'terminal_minus_witness', 'full_witness')
DIFFERENCES = {'terminal_lift', 'teacher_lift', 'teacher_minus_witness', 'terminal_minus_witness'}
TAIL = .05 / (2 * len(CASES) * len(MEASURES))
SOURCE_RECEIPT = 'wide_transfer/local-scope-action-history-verification.json'
SOURCES = (
    'WIDE_TRANSFER_LOCAL_SCOPE_SUPPLIED_STATE.md',
    f'.github/workflows/wide-transfer-{BASE}.yml',
    'wide_transfer/local_scope_supplied_state.py',
    'wide_transfer/supplied_state_return_fit.py',
    'wide_transfer/verify_local_scope_observation_support.py',
    SOURCE_RECEIPT,
)


def measure(identity):
    panel = external if identity[0] in external.NOMINATIONS else support.design
    with (patch.object(support, 'design', panel),
          patch.object(expanded, 'expanded_capacity', previous.action_capacity),
          patch.object(previous, 'action_capacity', supplied.capacity),
          patch.object(support.prior.live, 'CheckedPolicy', previous.memory.ActionHistoryPolicy)):
        matched = previous.measure(identity)
    control = matched.pop('reading_history')
    candidate = matched.pop('action_history')
    return dict(matched, action_history=control, supplied_state=candidate)


def evaluate(identities, workers):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(measure, identities))


def statistics(row):
    control, candidate = row['action_history']['gains'], row['supplied_state']['gains']
    witness = candidate[support.GUARDED]
    terminal, teacher = candidate[support.TERMINAL], candidate[support.TAUGHT]
    return dict(action_terminal=control[support.TERMINAL], supplied_terminal=terminal,
                terminal_lift=terminal - control[support.TERMINAL], action_teacher=control[support.TAUGHT],
                supplied_teacher=teacher, teacher_lift=teacher - control[support.TAUGHT],
                guarded_witness=witness, teacher_minus_witness=teacher - witness,
                terminal_minus_witness=terminal - witness, full_witness=candidate[support.WITNESS])


def summarize(rows):
    cells = []
    with patch.object(support, 'TAIL', TAIL):
        for family, law in CASES:
            group = [row for row in rows if (row['family'], row['law']) == (family, law)]
            if [row['draw'] for row in group] != list(DRAWS):
                raise ValueError('require the full prospective matched roster')
            estimates = [statistics(row) for row in group]
            train_charge = mean(row['supplied_state']['fit_charge'] for row in group)
            readings = mean(len(row['supplied_state']['vocabulary']) for row in group)
            for name in MEASURES:
                bounds = support.interval([record[name] for record in estimates],
                                          low=-1. if name in DIFFERENCES else 0.)
                cells.append(dict(family=family, law=law, measure=name, draws=len(group), tail=TAIL,
                                  retained_readings=readings, fit_charge=train_charge, **bounds))
    return cells


def verdict(cells):
    results = {}
    for family, law in CASES:
        lower = {cell['measure']: cell['lower'] for cell in cells if cell['family'] == family}
        results[family] = dict(law=law, teacher_lift_10=lower['teacher_lift'] >= .10,
                               teacher_near_witness=lower['teacher_minus_witness'] >= -.05,
                               terminal_lift_5=lower['terminal_lift'] >= .05,
                               terminal_near_witness=lower['terminal_minus_witness'] >= -.05,
                               teacher_80=lower['supplied_teacher'] >= .80,
                               terminal_80=lower['supplied_terminal'] >= .80,
                               full_witness_95=lower['full_witness'] >= .95)
    phase = results[PHASE[0]]
    teacher = phase['teacher_lift_10'] and phase['teacher_near_witness']
    terminal = phase['terminal_lift_5'] and phase['terminal_near_witness']
    return dict(cases=results, phase_teacher_gap_closed=teacher, phase_terminal_gap_closed=terminal,
                terminal_gain_in_two=sum(gates['terminal_lift_5'] for gates in results.values()) >= 2,
                passed=teacher and terminal)


def manifest(engineering, *, parent):
    verified = read_json(support.ROOT / SOURCE_RECEIPT)
    if (verified['registration'] != parent or verified['draws'] != len(previous.DRAWS) * len(previous.CASES)
            or verified['byte_exact'] != len(previous.CASES) * (1 + 2 * previous.SHARDS)):
        raise ValueError('the action-history comparison must be verified before the next development cycle')
    return dict(parent=parent, prior_report=verified['report_sha256'], cases=[list(case) for case in CASES],
                sources={path: file_hash(support.ROOT / path) for path in SOURCES}, first_draw=DRAWS.start,
                last_draw=DRAWS.stop - 1, reserved=RESERVED, shards=SHARDS, fit=FIT, assess=ASSESS,
                engineering=engineering)


def engineering(output, workers, register):
    supplied.engineering()
    rows = evaluate([(*case, RESERVED) for case in CASES], workers)
    if len(rows) != len(CASES) or not all(0. <= statistics(row)['supplied_terminal'] <= 1. for row in rows):
        raise ValueError('require the supplied-state terminal fit on each reserved condition')
    write_json(output, rows)
    digest = file_hash(output)
    if register:
        write_json(LOCK, support.manifest(digest))
    elif digest != read_json(LOCK)['engineering']:
        raise ValueError('the protected engineering case differs from its registered identity')


def registration():
    with previous.registration():
        parent = support.seal()
    return patch.multiple(support, BASE=BASE, CASES=CASES, DRAW_IDS=DRAWS, RESERVED=RESERVED, LOCK=LOCK,
                          evaluate=evaluate, engineering=engineering, summarize=summarize, verdict=verdict,
                          manifest=partial(manifest, parent=parent))


if __name__ == '__main__':
    with registration():
        if len(sys.argv) > 1 and sys.argv[1] == 'verify':
            with patch.object(archive_checks, 'BASE', BASE):
                archive_checks.verify_artifacts()
        else:
            support.main()

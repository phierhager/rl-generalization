"""Compare whole compatible plans with greedy choices from the same public catalogues."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import causal_timing_external_panel as latest
from wide_transfer import exclusive_preview as representation
from wide_transfer import pending_event_study as base
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import validated_structure_external_panel as earlier
from wide_transfer.study import upper_binomial
from wide_transfer.verify import ROOT


GREEDY, JOINT = 'greedy_compatible_choices', 'joint_compatible_choices'
ARMS = GREEDY, JOINT
MATCHING, INTERVAL, CONTROL = latest.tasks.MATCHING, earlier.tasks.INTERVALS, latest.tasks.POLLING
REFUSAL = latest.REFUSAL
FAMILIES = {MATCHING: latest, INTERVAL: earlier, CONTROL: latest, REFUSAL: latest}
TARGETS = frozenset(product((MATCHING, INTERVAL), ('stationary', 'actions')))
SHARDS = base.SHARDS
DRAWS, ENGINEERING = tuple(range(2023400, 2023912)), 2023999
LOCK = ROOT / 'wide_transfer/exclusive-preview-lock.json'
SOURCES = (
    'WIDE_TRANSFER_EXCLUSIVE_PREVIEW.md', '.github/workflows/wide-transfer-exclusive-preview.yml',
    'wide_transfer/exclusive_preview.py', 'wide_transfer/exclusive_preview_study.py',
    'wide_transfer/pending_event_study.py', 'wide_transfer/relational_preview.py',
    'wide_transfer/causal-timing-external-lock.json', 'wide_transfer/causal-timing-external-panel-verdict.json',
    'wide_transfer/validated-structure-external-lock.json', 'wide_transfer/relational-preview-lock.json',
)


def laws(family):
    if family == CONTROL:
        return 'stationary', *base.scope.ADVERSE
    return FAMILIES[family].regimes(family)


def case(identity):
    with patch.multiple(base, FAMILIES=FAMILIES, ARMS=ARMS, UNORDERED=GREEDY, ORDERED=JOINT, REFUSAL=REFUSAL,
                        TAG='checked_exclusive_preview_catalogue', representation=representation):
        return base.case(identity)


def signature():
    latest.lock()
    earlier.lock()
    base.seal()
    return {name: harness.file_hash(ROOT / name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK) != signature():
        raise ValueError('the registered exclusive preview comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family, law=law, shard=shard) for family in sorted(FAMILIES)
            for law, shard in product(laws(family), range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0 <= shard < SHARDS:
        raise ValueError('the record requires the registered family, law and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family, law, draw) for draw in draws]


def cell(rows, arm):
    with patch.multiple(base, UNORDERED=GREEDY, REFUSAL=REFUSAL):
        result = base.cell(rows, arm)
    if result['family'] == REFUSAL:
        result['refusal_upper'] = upper_binomial(result['draws'] - result['refused'], result['draws'], .00005)
    return result


def verdict(cells):
    evaluated = [row for row in cells if row['arm'] == JOINT and row['family'] != REFUSAL]
    target = [row for row in evaluated if (row['family'], row['law']) in TARGETS]
    matching = [row for row in target if row['family'] == MATCHING]
    negative = [row for row in evaluated if row['family'] == CONTROL]
    refusal = [row for row in cells if row['family'] == REFUSAL]
    lift = f'lift_over_{GREEDY}'
    gates = dict(
        joint_80=len(target) == len(TARGETS) and all(row['joint_80'] for row in target),
        matching_lift=len(matching) == 2 and all(row[lift] >= .10 for row in matching),
        preservation=all(row[lift] >= -.05 for row in target),
        scope=all(row['scope_failures'] == 0 for row in evaluated),
        harm=all(row['unconditional_upper'] <= .05 and
                 (row['conditional_upper'] is None or row['conditional_upper'] <= .05) for row in evaluated),
        negative_control=all(row['candidate_draws'] == row['approved'] == 0 for row in negative),
        refusal=all(row['refused'] == row['draws'] and row['refusal_upper'] <= .05 for row in refusal),
    )
    return dict(gates=gates, passed=all(gates.values()))


TRIAL = SimpleNamespace(FAMILIES={family: SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS, matrix=matrix, case=case)


def registration():
    return patch.multiple(harness, SHARDS=SHARDS, trial=TRIAL, seal=seal, roster=roster, cell=cell, verdict=verdict)


if __name__ == '__main__':
    with patch.object(cli, 'registration', registration):
        cli.main()

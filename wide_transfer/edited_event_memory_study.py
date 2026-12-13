"""Compare a checked edit accumulator with the same memory that ignores deletions."""

from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

from wide_transfer import adaptive_history_external_panel as latest
from wide_transfer import composed_feedback_external_panel as earlier
from wide_transfer import pending_event_study as base
from wide_transfer import ranking_feature_selection_study as harness
from wide_transfer import readout_decision_selection_study as cli
from wide_transfer import edited_event_memory as representation
from wide_transfer.verify import ROOT


IGNORE, APPLY = 'ignore_edits', 'apply_edits'
ARMS = IGNORE, APPLY
REFUSAL, TARGET = latest.REFUSAL,latest.tasks.CHECKSUM
FAMILIES = {**dict.fromkeys(latest.FAMILIES,latest),earlier.tasks.STACK:earlier}
SHARDS = base.SHARDS
DRAWS, ENGINEERING = tuple(range(2013000,2013512)), 2013599
LOCK = ROOT/'wide_transfer/edited-event-memory-lock.json'
SOURCES = ('WIDE_TRANSFER_EDITED_EVENT_MEMORY.md', '.github/workflows/wide-transfer-edited-event-memory.yml',
           'wide_transfer/edited_event_memory_study.py','wide_transfer/edited_event_memory.py',
           'wide_transfer/adaptive-history-external-lock.json','wide_transfer/adaptive-history-external-panel-verdict.json',
            'wide_transfer/pending-event-order-lock.json','wide_transfer/pending_event_study.py',
           'wide_transfer/relational-preview-verdict.json')


def laws(family):
    design = FAMILIES[family]
    return design.regimes(family) if family==REFUSAL else ('stationary',design.NOMINATIONS[family],*base.scope.ADVERSE)


def case(identity):
    with patch.multiple(base,FAMILIES=FAMILIES,ARMS=ARMS,UNORDERED=IGNORE,ORDERED=APPLY,REFUSAL=REFUSAL,
                        TAG='authenticated_edited_events',representation=representation):
        return base.case(identity)


def signature():
    latest.lock()
    base.seal()
    return {name:harness.file_hash(ROOT/name) for name in SOURCES}


def seal():
    if harness.read_json(LOCK)!=signature():
        raise ValueError('the prospective edited event comparison changed')
    return harness.file_hash(LOCK)


def matrix(shards=SHARDS):
    seal()
    return [dict(task=family,law=law,shard=shard) for family in sorted(FAMILIES)
            for law,shard in product(laws(family),range(shards))]


def roster(family,law,shard,engineering=False):
    if family not in FAMILIES or law not in laws(family) or not 0<=shard<SHARDS:
        raise ValueError('the record requires the registered task and shard')
    draws = (ENGINEERING,) if engineering else DRAWS[shard::SHARDS]
    return [(family,law,draw) for draw in draws]


def cell(rows,arm):
    with patch.multiple(base,UNORDERED=IGNORE,REFUSAL=REFUSAL):
        return base.cell(rows,arm)


def verdict(cells):
    with patch.multiple(base,UNORDERED=IGNORE,ORDERED=APPLY,REFUSAL=REFUSAL,TARGET=TARGET):
        result = base.verdict(cells)
    result['gates']['edit_lift'] = result['gates'].pop('ordering_lift')
    return result


TRIAL = SimpleNamespace(FAMILIES={family:SimpleNamespace(MEMORY_FAMILY=family) for family in FAMILIES},
                        ARMS=ARMS,matrix=matrix,case=case)


def registration():
    return patch.multiple(harness,SHARDS=SHARDS,trial=TRIAL,seal=seal,roster=roster,cell=cell,verdict=verdict)


if __name__=='__main__':
    with patch.object(cli,'registration',registration):
        cli.main()

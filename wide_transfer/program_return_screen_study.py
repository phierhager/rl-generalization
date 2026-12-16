"""Register fresh disclosed draws for the charged complete-policy screen."""

from itertools import product

from confirmatory.study import file_hash, read_json
from wide_transfer import program_return_screen_runner as study
from wide_transfer import return_map_transfer_external as earlier
from wide_transfer import return_probe_structure_external as recent
from wide_transfer.verify import ROOT


BASE = 'program-return-screen-development'
LOCK = ROOT / f'wide_transfer/{BASE}-lock.json'
PREVIOUS_VERIFICATION = ROOT / 'wide_transfer/return-probe-structure-external-verification.json'
REFUSAL = recent.REFUSAL
STACK, CONVERTER, GROUP = earlier.tasks.STACK, earlier.tasks.CONVERTER, earlier.tasks.GROUP
CLIFF, AUTOFOCUS, CHANNEL, MELODY = tuple(recent.NOMINATIONS)
PANELS = {STACK: earlier, CONVERTER: earlier, GROUP: earlier, **dict.fromkeys(recent.FAMILIES, recent)}
NOMINATIONS = {STACK: 'objective', **recent.NOMINATIONS}
ROSTER = {
    STACK: earlier.regimes(STACK),
    CONVERTER: ('dynamics',),
    GROUP: ('objective',),
    CLIFF: ('objective',),
    AUTOFOCUS: ('dynamics',),
    CHANNEL: ('observation',),
    MELODY: ('stationary', 'observation', 'actions', 'aliased', 'misdirected'),
    REFUSAL: recent.regimes(REFUSAL),
}
FAMILIES = {family: PANELS[family].FAMILIES[family] for family in ROSTER}
SOURCES = (
    'WIDE_TRANSFER_PROGRAM_RETURN_SCREEN_LIVE_PROTOCOL.md',
    '.github/workflows/wide-transfer-program-return-screen-development.yml',
    'wide_transfer/checked_program_return_screen.py',
    'wide_transfer/program_return_direction_development.py',
    'wide_transfer/frequent_gap_schedule_development.py',
    'wide_transfer/passive_schedule_context_development.py',
    'wide_transfer/program_return_screen_runner.py',
    'wide_transfer/program_return_screen_study.py',
    'wide_transfer/verify_program_return_screen_report.py',
    'wide_transfer/return-probe-structure-external-verification.json',
)
reference, witness = recent.reference, recent.witness


def Episodes(family, law, switch, seed):
    return PANELS[family].Episodes(family, law, switch, seed)


def regimes(family):
    return ROSTER[family]


def ceiling(family, law):
    return PANELS[family].ceiling(family, law)


def manifest():
    previous, disclosed = recent.lock(), earlier.lock()
    receipt = read_json(PREVIOUS_VERIFICATION)
    if (receipt['registration'] != previous or receipt['shards'] != 240 or receipt['matched_draws'] != 15360
            or receipt['histories'] != receipt['byte_exact'] or not receipt['report'] or len(receipt['report_sha256']) != 64):
        raise ValueError('require the verified completed held-out report before registering changed settings')
    return dict(previous=previous, disclosed=disclosed, sources={path: file_hash(ROOT/path) for path in SOURCES})


def lock():
    if read_json(LOCK) != manifest():
        raise ValueError('the complete-policy screening registration changed')
    return file_hash(LOCK)


def matrix(shards=study.SHARDS):
    lock()
    return [dict(task=family, law=law, shard=shard) for family, laws in ROSTER.items()
            for law, shard in product(laws, range(shards))]


def roster(family, law, shard, engineering=False):
    if family not in FAMILIES or law not in regimes(family) or not 0 <= shard < study.SHARDS:
        raise ValueError('choose a registered screening cell')
    draws = (study.ENGINEERING,) if engineering else study.DRAWS[shard::study.SHARDS]
    return [(family, law, draw) for draw in draws]

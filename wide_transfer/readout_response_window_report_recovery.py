"""Rebuild the summary from the original qualification's signed family reports."""

import argparse
from pathlib import Path
from unittest.mock import patch

from confirmatory.study import file_hash, read_json
from wide_transfer import readout_response_window_external_panel as design
from wide_transfer import readout_response_window_study as study
from wide_transfer.verify import ROOT


RECEIPT = ROOT/'wide_transfer/readout-response-window-report-recovery.json'
ORIGINAL = 49115132535, '114327e87e6fac3b8294be799d424e292b06baf1'


def rebuild(source, output):
    record = read_json(RECEIPT)
    if (record['run'], record['commit']) != ORIGINAL or record['lock'] != design.lock():
        raise ValueError('recovery requires the original qualification and frozen settings')
    fragments = list(source.rglob('*.json'))
    expected = {family+'.json':signature['file_sha256'] for family, signature in record['families'].items()}
    actual = {path.name:file_hash(path) for path in fragments}
    if (set(record['families']) != set(design.FAMILIES) or len(fragments) != len(expected) or actual != expected):
        raise ValueError('recovery requires each original signed family report once')
    # The shared assembler passes this legacy field to the verdict adapter.
    # This study scores all enrolled families, so the adapter ignores it.
    with patch.object(design, 'MEMORY_FAMILY', None, create=True):
        study.assemble(design, source, output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    rebuild(**vars(parser.parse_args()))

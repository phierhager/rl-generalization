"""Run the sealed motion learner on a later registered external panel."""

from importlib import import_module
from itertools import product
from unittest.mock import patch

from wide_transfer import interventional_motion_transfer as study
from wide_transfer import persistent_event_external_study as runner
from wide_transfer import recurrent_context_transfer_study as reports
from wide_transfer.envelope_panel import OUTSIDE
from wide_transfer.recurrent_replication_evaluation import NOMINATED_LAWS
from wide_transfer.scope_monitor_evaluation import LAWS


NAMESPACE = 'external-interventional-motion-recertification'
DRAWS = tuple(range(1954000, 1955024))
ENGINEERING = 1955999
QUALIFICATION_SHARDS, REFUSAL_SHARDS = 64, 8


def matrix(design):
    design.lock()
    families = design.PANEL.families
    qualified = {family for family, spec in families.items() if spec.qualified}
    counts = {family: QUALIFICATION_SHARDS if spec.qualified else REFUSAL_SHARDS for family, spec in families.items()}
    if (design.PANEL.namespace != NAMESPACE or design.PANEL.families != design.FAMILIES
            or design.DRAWS != DRAWS or design.ENGINEERING != ENGINEERING or design.SHARDS != counts
            or len(families) != 4 or len(qualified) != 3 or design.PANEL.controls != len(OUTSIDE)
            or set(design.NOMINATIONS) != qualified or design.PANEL.nominations != design.NOMINATIONS
            or sorted(design.NOMINATIONS.values()) != sorted(NOMINATED_LAWS)
            or any(tuple(design.regimes(family)) != (LAWS if spec.qualified else OUTSIDE)
                   for family, spec in families.items())):
        raise ValueError('the external motion panel changed the registered roster or edits')
    jobs = (dict(family=family, shard=shard) for family, count in counts.items() for shard in range(count))
    return dict(include=sorted(jobs, key=lambda row: (row['shard'], row['family'])))


def evaluate(identity, registration):
    panel = import_module(registration).PANEL
    row = panel.case(*identity)
    study.validate(panel, row, identity)
    return row


def assemble(design, source, output):
    def verdict(cells, _):
        required = set(product(design.NOMINATIONS, LAWS, study.PHASES))
        present = {(cell['family'], cell['regime'], cell['phase']) for cell in cells
                   if cell['qualified'] and cell['arm'] == study.PRIMARY}
        if present != required:
            raise ValueError('the external qualification needs all primary checkpoints')
        return study.verdict(cells, design.NOMINATIONS)

    with patch.multiple(reports, DRAWS=DRAWS, ARMS=study.ARMS, matrix=matrix, verdict=verdict):
        reports.assemble(design, source, output)


if __name__ == '__main__':
    with patch.multiple(runner, matrix=matrix, evaluate=evaluate, assemble=assemble):
        runner.main()

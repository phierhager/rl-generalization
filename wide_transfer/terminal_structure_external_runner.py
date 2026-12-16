"""Connect the shared workflow harness to the sealed evaluation signature."""

from contextlib import contextmanager
from unittest.mock import patch

from wide_transfer import terminal_structure_external_study as study


SHARDS, matrix, harness = study.SHARDS, study.matrix, study.harness
sealed_evaluate = study.evaluate


def evaluate(identity, registration):
    return sealed_evaluate(identity, registration)


@contextmanager
def registration(design):
    with patch.object(study, 'evaluate', evaluate), study.registration(design):
        yield


if __name__ == '__main__':
    with patch.multiple(study.cli, registration=registration, matrix=matrix):
        study.cli.main()

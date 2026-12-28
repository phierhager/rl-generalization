"""Authenticate the witness admission diagnostic and replay prespecified histories."""

from unittest.mock import patch

from wide_transfer import verify_public_history_reuse_external_report as verification
from wide_transfer import witness_audit_boundary as diagnostic


if __name__ == '__main__':
    with (patch.object(diagnostic, 'study', diagnostic, create=True),
          patch.object(verification, 'design', diagnostic)):
        verification.main()

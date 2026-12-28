"""Normalize repeated rule references once during an immutable receipt audit."""

from unittest.mock import patch

from wide_transfer import recurrent_failure_budget_receipts as receipts


def verify(check, *args):
    normalized = {}

    def convert(value):
        if not isinstance(value, (list, tuple)):
            return value
        key = id(value)
        cached = normalized.get(key)
        if cached is not None:
            return cached[1]
        result = tuple(map(convert, value))
        normalized[key] = value, result
        return result

    with patch.object(receipts, 'tuples', convert):
        return check(*args)

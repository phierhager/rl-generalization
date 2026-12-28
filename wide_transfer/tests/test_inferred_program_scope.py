from types import SimpleNamespace
from unittest import TestCase

from wide_transfer import inferred_complete_programs as programs
from wide_transfer import live_inferred_complete_programs as service
from wide_transfer import sparse_command_readback as readbacks


def make_trial(reply):
    return SimpleNamespace(observation=(1,), trace=(
        (12, 2, SimpleNamespace(observation=(reply,), done=False)),
        (11, -1, SimpleNamespace(observation=(0,), done=True)),
    ))


class InferredProgramScopeTests(TestCase):
    def setUp(self):
        readback = readbacks.AffineReadback(0, 4, ((2, 196), (3, 197)))
        rule = programs.Policy(readback, (2, 3), 0, 0, -1)
        self.archive = service.Archive((((service.live.core.TAG, programs.TAG, rule.specification), ()),), readback, ())

    def test_reply_contradiction_survives_fallback_before_terminal_frame(self):
        self.assertTrue(service.prefix_contradiction(make_trial(201), self.archive, -1))
        self.assertFalse(service.prefix_contradiction(make_trial(200), self.archive, -1))

    def test_incomplete_ordinary_readback_without_reply_does_not_contradict(self):
        trial = SimpleNamespace(observation=(1,), trace=((12, -1, SimpleNamespace(observation=(0,), done=True)),))
        self.assertFalse(service.prefix_contradiction(trial, self.archive, -1))

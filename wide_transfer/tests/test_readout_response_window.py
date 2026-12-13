import unittest

from wide_transfer.acquired_readout_roles import Role
from wide_transfer.readout_response_window import SingleReply


class Reference:
    fallback = 9

    def __init__(self):
        self.representation = self

    def start(self, reading):
        return reading

    def advance(self, _state, _command, reading):
        return reading

    def action(self, _state, _remaining):
        return 0


def controller():
    roles = (Role(10, 3, (1, 2, 3), (20, 21)), Role(11, 4, (1, 2, 3), (20, 21)))
    return SingleReply(Reference(), roles, {10, 11, 12, 30}, (), lambda *_: 5, (30,), evidence=True)


class ReplyWindowTest(unittest.TestCase):
    def test_valid_time_shifts_preserve_the_decision_history(self):
        visits = []
        for following in ((20, 12, 12, 30), (12, 12, 20, 30)):
            actor = controller()
            state = actor.start((10,))
            for reading in following:
                state = actor.advance(state, actor.action(state, 20), (reading,))
            self.assertEqual(actor.action(state, 20), 5)
            visits.append(actor.visits)
        self.assertEqual(visits[0], visits[1])

    def test_a_second_reply_to_a_consumed_query_vetoes_the_decision(self):
        actor = controller()
        state = actor.start((10,))
        for reading in (20, 21, 30):
            state = actor.advance(state, actor.action(state, 20), (reading,))
        self.assertEqual(actor.action(state, 20), 0)
        self.assertFalse(actor.visits)
        for reading in (10, 20, 30):
            state = actor.advance(state, actor.action(state, 20), (reading,))
        self.assertEqual(actor.action(state, 20), 5)

    def test_identical_payload_cannot_be_assigned_to_two_queries(self):
        actor = controller()
        state = actor.start((10,))
        for reading in (11, 20, 30):
            state = actor.advance(state, actor.action(state, 20), (reading,))
        self.assertEqual(actor.action(state, 20), 0)
        self.assertFalse(actor.visits)

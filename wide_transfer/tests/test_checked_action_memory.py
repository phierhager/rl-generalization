import unittest

from wide_transfer import checked_action_memory as memory
from wide_transfer.checked_frame_memory import Frame, Program


class Reference:
    fallback = 9
    representation = None

    def __init__(self):
        self.representation = self

    def start(self, observation):
        return observation

    def advance(self, _old, _command, observation):
        return observation

    def action(self, _observation, _remaining):
        return 8


class ActionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.frame = Frame(10, 11, ((2, 7), (4, 6)), False)
        self.program = Program(memory.TOGGLE_HIGH, (((2, 4), 1), ((2, 6), 3), ((7, 4), 3), ((7, 6), 1)))

    def test_executed_commit_command_turns_the_register(self):
        actor = memory.controller(Reference(), self.frame, self.program)
        state = actor.start(10)
        for command, reading in ((3, 2), (3, 4), (3, 11)):
            state = actor.advance(state, command, reading)
        self.assertEqual(actor.action(state, 20), 1)
        for command, reading in ((3, 10), (3, 2), (3, 4), (3, 11)):
            state = actor.advance(state, command, reading)
        self.assertEqual(actor.action(state, 16), 3)
        self.assertEqual(actor.action(state, 16, abort=True), 9)

    def test_replayed_matches_use_actual_commands_from_preceding_frames(self):
        search = memory.search(self.frame, (self.program,), .2)
        words = (10, 2, 4, 11, 10, 2, 4, 11)
        commands = (8, 8, 8, 3, 8, 8, 8, 3)
        search.observe((words, commands, .93), self.program)
        self.assertEqual(search.matches, [(1,)])
        self.assertEqual(search.nominate(.2), self.program)


if __name__ == '__main__':
    unittest.main()

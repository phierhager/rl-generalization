import unittest
from itertools import product
from random import Random

from wide_transfer.checked_additive_recipe import RecipePolicy, infer
from wide_transfer.live_recipe_handoff_development import checked_chart


def fixture():
    rng = Random(7023)
    counts = [(first, second) for first, second in product(range(5), repeat=2) if first + second <= 4]
    effects = (0, 5, 21, 33)
    histories = []
    for _ in range(8):
        path = []
        for first, second in counts:
            reading = 10000 + 931 * first + 133 * second
            for _ in range(4):
                command = rng.randrange(4)
                path.extend(((0, rng.randrange(4)), (reading, command)))
                reading += effects[command]
        histories.append(tuple(path))
    return tuple(histories)


class RecipeModelTests(unittest.TestCase):
    def test_recovers_control_effects_and_distinguishes_neutral_from_retreat(self):
        model = infer(fixture(), (0, 1, 2, 3))
        self.assertEqual((model.idle, model.period, model.neutral), (0, 4, 0))
        self.assertEqual(dict(model.effects), {0: 0, 1: 5, 2: 21, 3: 33})
        self.assertEqual(dict(model.counts)[10000 + 931 + 133], (1, 1, 2))
        policy = RecipePolicy(model, (1, 2, 3), 127)
        state = policy.start(0)
        self.assertEqual(policy.action(state, 120), 0)
        state = policy.advance(state, 0, 10000 + 931 + 133)
        self.assertEqual(policy.action(state, 119), 1)
        state = policy.advance(state, 1, 0)
        self.assertEqual(policy.action(state, 118), 0)
        state = policy.advance(state, 0, 10000 + 931 + 133 + 7)
        self.assertEqual(policy.action(state, 117), 127)

    def test_rejects_an_unvalidated_recode(self):
        histories = fixture()
        unique = sorted({reading for path in histories for reading, _ in path})
        recoded = list(unique)
        Random(230).shuffle(recoded)
        encoding = dict(zip(unique, recoded, strict=True))
        edited = [tuple((encoding[reading], command) for reading, command in path) for path in histories]
        self.assertIsNone(infer(edited, (0, 1, 2, 3)))

    def test_handoff_requires_current_command_effect_evidence(self):
        histories = fixture()
        chart = infer(histories, (0, 1, 2, 3))
        recorded = [(*tuple(zip(*path, strict=True)), 0.0) for path in histories]
        self.assertTrue(checked_chart(chart, recorded, 127))
        changed = [(tuple(word + 1 if word else word for word in words), commands, payout)
                   for words, commands, payout in recorded]
        self.assertFalse(checked_chart(chart, changed, 127))
        words, commands, payout = recorded[0]
        self.assertFalse(checked_chart(chart, [(words[:-1], commands, payout)], 127))

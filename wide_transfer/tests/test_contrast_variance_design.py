import unittest

from wide_transfer.contrast_variance_design import allocate


class ContrastVarianceDesignTests(unittest.TestCase):
    def test_unconstrained_path_allocation_matches_the_square_root_solution(self):
        result = allocate([[1, 0], [0, 1]], [1, 4], [.2, .8])
        self.assertAlmostEqual(result.weights[0], .5, places=6)
        self.assertAlmostEqual(result.weights[1], .5, places=6)
        self.assertAlmostEqual(result.moment_cost, 5., places=6)
        self.assertAlmostEqual(result.optimum_lower, result.moment_cost, delta=1e-6)

    def test_one_logger_can_cover_two_distinct_contrast_paths(self):
        result = allocate([[1., 0., 1.], [0., 1., 1.]], [2, 2, 3], [.5, .5])
        self.assertAlmostEqual(result.weights[2], 1., places=6)
        self.assertAlmostEqual(result.moment_cost, 3., places=6)
        self.assertAlmostEqual(result.optimum_lower, 3., places=6)

    def test_shared_paths_with_zero_contrast_need_no_logging_mass(self):
        result = allocate([[1, 0], [0, 1]], [1, 1], [0., .4])
        self.assertAlmostEqual(result.weights[1], 1., places=6)
        self.assertAlmostEqual(result.moment_cost, .4, places=6)
        self.assertIsNone(allocate([[0, 0], [1, 1]], [1, 2], [.1, .2]))

"""Acceptance checks are independent of solver and wave construction."""
import unittest
import numpy as np
from tests.test_component_migration import _context


class ComponentMilestoneValidationTest(unittest.TestCase):
    def test_partial_affinity_gain_is_not_a_formed_role(self):
        context, planner = _context()
        problem = planner._problem_from_context(context)
        valid, facts, reasons = problem.validate(problem.origin, [0])
        self.assertFalse(valid)
        self.assertIn("role_core_bounds", reasons)
        self.assertEqual(0, facts["roles"][0]["formed_devices"])

    def test_population_and_incoming_checks_are_independent(self):
        context, planner = _context()
        problem = planner._problem_from_context(context)
        target = np.array([0, 1, 0, 1])
        self.assertTrue(problem.validate(target, [0])[0])
        problem.movable[1] = False
        self.assertIn("fixed_resident_moved", problem.validate(target, [0])[2])
        problem.movable[1] = True
        wrong = np.array([1, 0, 1, 0])
        self.assertIn("incompatible_incoming", problem.validate(wrong, [0])[2])

    def test_spreading_is_within_each_role_domain(self):
        context, planner = _context()
        problem = planner._problem_from_context(context)
        problem.volume_ids = ("same",) * 4
        problem.volume_codes[:] = 0
        self.assertEqual(1., problem.spread(np.array([0, 0, 1, 1])))


if __name__ == "__main__":
    unittest.main()

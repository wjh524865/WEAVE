"""Checks that distinguish the manuscript's objectives from retired variants."""
import unittest

import numpy as np

from baselines.resources import BaselineSearchConfig
from weave.features.turnover import certify_adjacent_turnover_windows
from weave.migrator.affinity import retention_score_floor
from weave.migrator.model import ComponentMigrationConfig
from weave.migrator.planner import ComponentMigrationPlanner


class PaperContractTests(unittest.TestCase):
    def certify(self, left, right, **kwargs):
        return certify_adjacent_turnover_windows(
            np.asarray(left), np.asarray(right),
            previous_available=np.ones(len(left), dtype=bool),
            current_available=np.ones(len(right), dtype=bool), **kwargs)

    def test_overlap_counts_changes_inside_the_same_dominant_component_set(self):
        # Both dominant sets are {0, 1}; their shared probability mass is only .6.
        result = self.certify([[.6, .4]], [[.2, .8]], stability_threshold=.7)
        np.testing.assert_allclose(result.shared_mass, [.6])
        self.assertFalse(result.certified[0])

    def test_overlap_includes_the_entire_distribution_and_threshold_boundary(self):
        left = np.array([[.5, .3, .1, .1], [.7, .3, 0, 0]])
        right = np.array([[.5, .2, .2, .1], [0, 1, 0, 0]])
        result = self.certify(left, right, stability_threshold=.9)
        np.testing.assert_allclose(result.shared_mass, 1 - .5 * np.abs(left - right).sum(axis=1))
        np.testing.assert_array_equal(result.certified, [True, False])

    def test_missing_windows_never_certify_and_invalid_distributions_fail(self):
        result = certify_adjacent_turnover_windows(
            np.array([[0., 0.], [.4, .6]]), np.array([[.4, .6], [.4, .6]]),
            previous_available=np.array([False, True]),
            current_available=np.array([True, False]))
        self.assertFalse(result.certified.any())
        np.testing.assert_array_equal(result.shared_mass, [0., 0.])
        for values in ([[.4, .4]], [[float('nan'), .4]], [[-.1, 1.1]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.certify(values, [[.5, .5]])

    def test_total_reference_retention_includes_neutral_contribution(self):
        # Reference total 100 includes a neutral baseline of 50. The paper
        # requires 95, not 50 + .95 * (100 - 50) = 97.5.
        self.assertEqual(95., retention_score_floor(100., .95))
        self.assertEqual(0., retention_score_floor(0., 1.))
        self.assertEqual(.5, ComponentMigrationPlanner().neutral_affinity)
        for eta in (0., 1.01, float('nan')):
            with self.assertRaises(ValueError):
                retention_score_floor(100., eta)

    def test_terminal_resource_defaults_match_evaluation(self):
        for config in (ComponentMigrationConfig(), BaselineSearchConfig()):
            self.assertEqual(.01, config.capacity_tolerance)
            self.assertEqual(.20, config.write_tolerance)


if __name__ == '__main__':
    unittest.main()

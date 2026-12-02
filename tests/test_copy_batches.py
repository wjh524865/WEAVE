"""Capacity-safe copy-batch regression tests."""
import unittest
import numpy as np
from weave.migrator.waves import validate_copy_waves, plan_copy_waves

class RoleFormationScheduleTests(unittest.TestCase):
    def test_joint_wave_unlocks_full_planned_capacity_exchange(self):
        origin, target = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0])
        live = np.full(4, 5)
        diagnostics = []
        batches, delayed = plan_copy_waves(origin=origin, target=target, live=live,
            planned=np.array([10, 10]), execution=np.array([20, 20]),
            peak_fraction=.9, diagnostics=diagnostics)
        self.assertFalse(delayed)
        self.assertEqual(1, len(batches))
        self.assertEqual({1, 3}, set(batches[0]))
        self.assertEqual("closed_wave", diagnostics[0]["kind"])
        checked = validate_copy_waves(batches=batches, origin=origin, target=target, live=live,
            planned=np.array([10, 10]), execution=np.array([20, 20]), copy_peak_fraction=.9)
        self.assertTrue(checked["complete"])
        self.assertEqual(.75, checked["maximum_copy_peak_over_execution"])

    def test_outgoing_is_not_spendable_before_commit(self):
        origin, target, live = np.array([0, 1]), np.array([1, 0]), np.array([10, 10])
        batches, delayed = plan_copy_waves(origin=origin, target=target, live=live,
                                             planned=np.array([20, 20]), execution=np.array([20, 20]),
                                             peak_fraction=.75)
        self.assertEqual(batches, [])
        self.assertEqual(delayed, [0, 1])

    def test_parallel_exchange_conserves_live_and_mapping(self):
        origin, target = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 0])
        live = np.array([8, 2, 8, 2])
        planned, execution = np.array([12, 12]), np.array([20, 20])
        batches, delayed = plan_copy_waves(origin=origin, target=target, live=live,
                                             planned=planned, execution=execution, peak_fraction=.6)
        result = validate_copy_waves(batches=batches, origin=origin, target=target,
                                 live=live, execution=execution, planned=planned)
        self.assertFalse(delayed)
        self.assertTrue(result["complete"])
        self.assertEqual(result["segments"], 2)
        self.assertAlmostEqual(result["maximum_copy_peak_over_execution"], .6)

    def test_independent_audit_rejects_double_move(self):
        with self.assertRaisesRegex(ValueError, "repeats"):
            validate_copy_waves(batches=[[0], [0]], origin=np.array([0]), target=np.array([1]),
                          live=np.array([2]), execution=np.array([10, 10]), planned=np.array([10, 10]))

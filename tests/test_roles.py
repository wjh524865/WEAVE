from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from weave.roles import ComponentRoleGenerator, RoleActivationConfig, RoleActivationGate, RoleGenerationConfig, RoleGenerationRequest
from weave.roles.components import build_behavior_atoms, discover_role_candidates
from weave.profiler import ProfileSnapshot, ComponentDecisionSnapshot
from weave.cluster.runner import OnlineClusterSimulator
from weave.cluster.policies.migration import MigrationContext
from weave.migrator import WeaveMigrationPolicy
from weave.cluster.state import ClusterState
from weave.placement.model import SSDDeviceSpec, SegmentSpec
from weave.simulator.capacity import SSDCapacityContract

class ComponentRoleGeneratorTest(unittest.TestCase):
    def test_balanced_supply_produces_verified_integer_roles(self) -> None:
        request = RoleGenerationRequest(
            snapshot_id="synthetic-balanced",
            representation_id="two-bin",
            component_labels=("short", "long"),
            segment_ids=tuple(f"s{i}" for i in range(8)),
            profiles=np.array([[1., 0.]] * 4 + [[0., 1.]] * 4),
            host_write_pages=np.full(8, 10),
            live_pages=np.full(8, 10),
            mature=np.ones(8, dtype=bool),
            device_count=4,
        )
        catalog = ComponentRoleGenerator().generate(request)
        self.assertEqual(catalog.verification["status"], "verified")
        self.assertEqual(sorted(role.device_count for role in catalog.roles), [2, 2])
        self.assertEqual(catalog.neutral.device_count, 0)
        self.assertAlmostEqual(sum(role.host_write_share for role in catalog.roles), 1.)
        self.assertAlmostEqual(sum(role.live_share for role in catalog.roles), 1.)

    @staticmethod
    def _activation_request(snapshot_id: str, profile) -> RoleGenerationRequest:
        return RoleGenerationRequest(
            snapshot_id=snapshot_id,
            representation_id="two-bin",
            component_labels=("early", "tail"),
            segment_ids=("a",),
            profiles=np.asarray([profile], dtype=float),
            profile_window_pages=np.asarray([20]),
            host_write_pages=np.asarray([10]),
            live_pages=np.asarray([10]),
            mature=np.asarray([True]),
            device_count=4,
            decision_timestamp_us=int(snapshot_id[1:]),
        )

    def test_roles_activate_once_then_refresh_only_after_changed_load_settles(self) -> None:
        gate = RoleActivationGate(RoleActivationConfig(
            total_variation_threshold=0.10,
            required_stable_pairs=1,
        ))
        first = gate.evaluate(self._activation_request("w1", (0.8, 0.2)))
        second = gate.evaluate(self._activation_request("w2", (0.6, 0.4)))
        third_request = self._activation_request("w3", (0.55, 0.45))
        third = gate.evaluate(third_request)
        duplicate = gate.evaluate(third_request)
        fourth = gate.evaluate(self._activation_request("w4", (0.53, 0.47)))
        changed = gate.evaluate(self._activation_request("w5", (0.30, 0.70)))
        refreshed = gate.evaluate(self._activation_request("w6", (0.29, 0.71)))
        reused = gate.evaluate(self._activation_request("w7", (0.28, 0.72)))

        self.assertEqual(first.reason, "awaiting_previous_window")
        self.assertAlmostEqual(second.total_variation, 0.2)
        self.assertFalse(second.publish_catalog)
        self.assertAlmostEqual(third.total_variation, 0.05)
        self.assertTrue(third.activated_now)
        self.assertTrue(third.publish_catalog)
        self.assertEqual(third.reason, "initial_catalog_publish")
        self.assertTrue(third.migration_allowed)
        self.assertFalse(duplicate.new_snapshot)
        self.assertFalse(duplicate.publish_catalog)
        self.assertEqual(duplicate.stable_pair_streak, 1)
        self.assertFalse(fourth.publish_catalog)
        self.assertFalse(fourth.activated_now)
        self.assertEqual(fourth.reason, "active_catalog_reused")
        self.assertEqual(fourth.active_snapshot_id, "w3")
        self.assertTrue(fourth.migration_allowed)
        self.assertFalse(changed.publish_catalog)
        self.assertTrue(changed.refresh_pending)
        self.assertEqual(changed.reason, "load_change_detected")
        self.assertFalse(changed.migration_allowed)
        self.assertTrue(refreshed.publish_catalog)
        self.assertFalse(refreshed.refresh_pending)
        self.assertEqual(refreshed.active_snapshot_id, "w6")
        self.assertEqual(refreshed.reason, "changed_load_catalog_publish")
        self.assertTrue(refreshed.migration_allowed)
        self.assertFalse(reused.publish_catalog)
        self.assertEqual(reused.reason, "active_catalog_reused")

    def test_transient_load_change_does_not_refresh_roles(self) -> None:
        gate = RoleActivationGate(RoleActivationConfig(
            total_variation_threshold=0.10,
            required_stable_pairs=1,
        ))
        gate.evaluate(self._activation_request("w1", (0.80, 0.20)))
        activated = gate.evaluate(
            self._activation_request("w2", (0.75, 0.25))
        )
        changed = gate.evaluate(
            self._activation_request("w3", (0.45, 0.55))
        )
        returned = gate.evaluate(
            self._activation_request("w4", (0.76, 0.24))
        )

        self.assertTrue(activated.publish_catalog)
        self.assertEqual(activated.active_snapshot_id, "w2")
        self.assertTrue(changed.refresh_pending)
        self.assertFalse(changed.publish_catalog)
        self.assertEqual(returned.reason, "load_returned_to_active")
        self.assertFalse(returned.refresh_pending)
        self.assertFalse(returned.publish_catalog)
        self.assertEqual(returned.active_snapshot_id, "w2")
        self.assertTrue(returned.migration_allowed)

    def test_active_anchor_detects_cumulative_gradual_drift(self) -> None:
        gate = RoleActivationGate(RoleActivationConfig(
            total_variation_threshold=0.10,
            required_stable_pairs=1,
        ))
        gate.evaluate(self._activation_request("w1", (0.80, 0.20)))
        gate.evaluate(self._activation_request("w2", (0.75, 0.25)))
        reused = gate.evaluate(
            self._activation_request("w3", (0.70, 0.30))
        )
        changed = gate.evaluate(
            self._activation_request("w4", (0.64, 0.36))
        )
        refreshed = gate.evaluate(
            self._activation_request("w5", (0.63, 0.37))
        )

        self.assertEqual(reused.reason, "active_catalog_reused")
        self.assertAlmostEqual(changed.total_variation, 0.06)
        self.assertAlmostEqual(changed.active_total_variation, 0.11)
        self.assertEqual(changed.reason, "load_change_detected")
        self.assertFalse(changed.publish_catalog)
        self.assertEqual(refreshed.reason, "changed_load_catalog_publish")
        self.assertTrue(refreshed.publish_catalog)
        self.assertEqual(refreshed.active_snapshot_id, "w5")

    def test_default_candidate_gate_admits_half_device_supply(self) -> None:
        request = RoleGenerationRequest(
            snapshot_id="half-device",
            representation_id="two-bin",
            component_labels=("early", "tail"),
            segment_ids=("half", "remainder"),
            profiles=np.asarray([[1.0, 0.0], [0.0, 1.0]]),
            host_write_pages=np.asarray([10, 70]),
            live_pages=np.asarray([10, 70]),
            mature=np.asarray([True, True]),
            device_count=4,
        )
        default_config = RoleGenerationConfig()
        atoms = build_behavior_atoms(request, default_config)
        _, candidates, _ = discover_role_candidates(
            atoms, request, default_config
        )
        _, historical_candidates, _ = discover_role_candidates(
            atoms,
            request,
            RoleGenerationConfig(minimum_candidate_device_demand=1.0),
        )

        self.assertEqual(default_config.minimum_candidate_device_demand, 0.5)
        self.assertIn(1, [item.signature_mask for item in candidates])
        self.assertNotIn(
            1, [item.signature_mask for item in historical_candidates]
        )

    def test_runner_publishes_catalog_only_after_activation(self) -> None:
        runner = object.__new__(OnlineClusterSimulator)
        runner.role_generator = ComponentRoleGenerator(RoleGenerationConfig(
            minimum_candidate_device_demand=5.0,
        ))
        runner.role_activation_gate = RoleActivationGate()
        runner.role_activation_decision = None
        runner.role_catalog = None
        runner.progress_callback = None

        for index, profile in enumerate(
            ((0.8, 0.2), (0.6, 0.4), (0.55, 0.45)),
            start=1,
        ):
            request = self._activation_request(f"w{index}", profile)
            runner._update_role_catalog(
                snapshot=ProfileSnapshot(
                    decision_timestamp_us=index,
                    horizon_seconds=1,
                    profiles={},
                    evidence={},
                    role_generation_request=request,
                ),
                known_segment_ids={"a"},
            )
            if index < 3:
                self.assertIsNone(runner.role_catalog)

        self.assertIsNotNone(runner.role_catalog)
        self.assertEqual(runner.role_catalog.snapshot_id, "w3")
        self.assertEqual(
            runner.role_catalog.diagnostics["activation"]["reason"],
            "initial_catalog_publish",
        )
        runner._update_role_catalog(
            snapshot=ProfileSnapshot(
                decision_timestamp_us=4,
                horizon_seconds=1,
                profiles={},
                evidence={},
                role_generation_request=self._activation_request(
                    "w4", (0.53, 0.47)
                ),
            ),
            known_segment_ids={"a"},
        )
        self.assertEqual(runner.role_catalog.snapshot_id, "w3")
        published_decision = runner.role_activation_decision
        runner._update_role_catalog(
            snapshot=ProfileSnapshot(
                decision_timestamp_us=5,
                horizon_seconds=1,
                profiles={},
                evidence={},
            ),
            known_segment_ids={"a"},
        )
        self.assertIs(runner.role_activation_decision, published_decision)
        self.assertEqual(runner.role_catalog.snapshot_id, "w3")

    def test_runner_rejects_turnover_live_placeholder(self) -> None:
        runner = object.__new__(OnlineClusterSimulator)
        runner.role_generator = ComponentRoleGenerator(RoleGenerationConfig())
        runner.role_activation_gate = None
        runner.role_activation_decision = None
        runner.role_catalog = None
        runner.progress_callback = None
        request = replace(
            self._activation_request("w1", (0.8, 0.2)),
            representation_id="turnover-risk-set-band10-v1",
            metadata={"live_pages_source": "placeholder_pending_checkpoint"},
        )

        with self.assertRaisesRegex(ValueError, "checkpoint-exact live pages"):
            runner._update_role_catalog(
                snapshot=ProfileSnapshot(
                    decision_timestamp_us=1,
                    horizon_seconds=1,
                    profiles={},
                    evidence={},
                    role_generation_request=request,
                ),
                known_segment_ids={"a"},
            )

    def test_no_candidate_is_a_verified_all_neutral_catalog(self) -> None:
        request = RoleGenerationRequest(
            snapshot_id="small",
            representation_id="two-bin",
            component_labels=("early", "tail"),
            segment_ids=("a/seg_000", "b/seg_000"),
            profiles=np.asarray([[0.5, 0.5], [0.5, 0.5]]),
            host_write_pages=np.asarray([10, 10]),
            live_pages=np.asarray([10, 10]),
            mature=np.asarray([True, True]),
            device_count=4,
        )
        catalog = ComponentRoleGenerator(
            RoleGenerationConfig(minimum_candidate_device_demand=5.0)
        ).generate(request)
        self.assertEqual(catalog.status, "no_specialized_supply")
        self.assertEqual(catalog.neutral.device_count, 4)
        self.assertEqual(catalog.roles, ())
        self.assertEqual(catalog.verification["status"], "verified")

        # Even an all-neutral decision must describe the actual resident
        # population and every device in the catalog; an empty one-device
        # placeholder violates the current component-planner contract.
        segments = tuple(SegmentSpec(v, 0, Path('/synthetic') / v) for v in ('a', 'b'))
        state = ClusterState(tuple(SSDDeviceSpec(i, 100, 100) for i in range(4)),
            {s.stable_id: s for s in segments}, dict(zip(request.segment_ids, (0, 1))))
        decision = ComponentDecisionSnapshot(snapshot_id=request.snapshot_id,
            representation_id=request.representation_id, component_labels=request.component_labels,
            segment_ids=request.segment_ids, volume_ids=('a', 'b'), profiles=request.profiles,
            host_write_pages=request.host_write_pages, available=request.mature,
            certified=np.zeros(2, dtype=bool), shared_mass=np.zeros(2),
            profile_window_slots=(0, 20), resource_window_slots=(0, 20))
        context = MigrationContext(state=state, role_catalog=catalog, component_decision=decision,
            live_pages_by_segment=dict(zip(request.segment_ids, (10, 10))),
            capacity_limits_by_ssd={i: SSDCapacityContract(100, 100, 100, 100) for i in range(4)})
        plan = WeaveMigrationPolicy().plan(context)
        self.assertEqual(plan.moves, ())
        self.assertEqual(
            plan.diagnostics["status"],
            "no_specialized_roles",
        )
        with self.assertRaisesRegex(ValueError, "independently verified"):
            WeaveMigrationPolicy().plan(
                MigrationContext(
                    state=state,
                    role_catalog=replace(
                        catalog, verification={"status": "failed"}
                    ),
                )
            )


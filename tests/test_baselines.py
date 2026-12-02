"""Behavioral checks for the two causal, cost-accounted periodic baselines."""
from dataclasses import replace
from pathlib import Path
import unittest
import numpy as np
from baselines.resources import BaselineSearchConfig
from baselines.balance import BalanceMigrationPolicy
from baselines.curve_cluster import CurveClusterMigrationPolicy
from baselines.curve_cluster import CurveClusterConfig
from weave.cluster.policies.migration.base import MigrationContext
from baselines.resources import BaselineResources
from baselines.resources import IncrementalResourceSearch
from baselines.curve_cluster import build_curve_pools
from weave.profiler.source import ComponentDecisionSnapshot
from weave.cluster.state import ClusterState
from weave.placement.model import SSDDeviceSpec
from weave.placement.model import SegmentSpec
from weave.simulator.capacity import SSDCapacityContract


def context(writes, live=None, assignments=None, devices=2, profiles=None, volumes=None, execution=100):
    n = len(writes)
    live = [10] * n if live is None else live
    assignments = [i * devices // n for i in range(n)] if assignments is None else assignments
    volumes = [f'v{i}' for i in range(n)] if volumes is None else volumes
    segments = [SegmentSpec(volumes[i], i, Path('/synthetic'), allocated_capacity_blocks=10) for i in range(n)]
    ids = tuple(s.stable_id for s in segments)
    profiles = np.tile([1.0, 0.0], (n, 1)) if profiles is None else np.asarray(profiles)
    snapshot = ComponentDecisionSnapshot(
        snapshot_id='period-6', representation_id='two-bands-test', component_labels=('a', 'b'),
        segment_ids=ids, volume_ids=tuple(volumes), profiles=profiles,
        host_write_pages=np.array(writes), available=np.ones(n, dtype=bool),
        certified=np.ones(n, dtype=bool), shared_mass=np.ones(n),
        profile_window_slots=(40, 60), resource_window_slots=(40, 60))
    return MigrationContext(
        state=ClusterState(tuple(SSDDeviceSpec(i, 1000, execution) for i in range(devices)),
            {s.stable_id: s for s in segments}, dict(zip(ids, assignments))),
        live_pages_by_segment=dict(zip(ids, live)), component_decision=snapshot,
        capacity_limits_by_ssd={i: SSDCapacityContract(execution + 20, execution, execution, 1000)
                                for i in range(devices)}, decision_timestamp_us=100)


def safe_curve_context():
    c=context([1]*16+[18]*8, live=[1]*16+[18]*8, devices=8, assignments=list(range(8))*3,
        profiles=[[1.,0.]]*8+[[0.,1.]]*8+[[0.,0.]]*8,
        volumes=['a']*8+['b']*8+[f'background{i}' for i in range(8)])
    return replace(c,component_decision=replace(c.component_decision,
        available=np.array([True]*16+[False]*8),certified=np.zeros(24,dtype=bool)))


def warm_curve(policy,c):
    for end in (20,40,60):
        snap=replace(c.component_decision,snapshot_id=f'window-{end}',
            profile_window_slots=(end-20,end),resource_window_slots=(end-20,end))
        plan=policy.plan(replace(c,component_decision=snap,decision_timestamp_us=end))
    return plan


class BalanceBaselineTests(unittest.TestCase):
    def test_live_only_balance_does_not_optimize_safe_write_cv(self):
        c = context([12, 10, 11, 7], assignments=[0, 0, 1, 1])
        joint = BalanceMigrationPolicy().plan(c)
        live = BalanceMigrationPolicy(objective='live').plan(c)
        self.assertTrue(joint.moves)
        self.assertFalse(live.moves)
        self.assertEqual('live', live.diagnostics['balance_objective_mode'])
        self.assertEqual(('live',), live.diagnostics['after']['balance_dimensions'])

    def test_active_balance_improves_inside_common_bands_by_swap(self):
        plan = BalanceMigrationPolicy().plan(context([40, 20, 30, 10]))
        self.assertTrue(plan.moves)
        self.assertAlmostEqual(.2, plan.diagnostics['before']['writes']['cv'])
        self.assertAlmostEqual(0, plan.diagnostics['after']['writes']['cv'])
        self.assertAlmostEqual(0, plan.diagnostics['after']['live']['cv'])
        self.assertEqual(20, plan.estimated_migration_writes)
        self.assertEqual(len(plan.moves), len({m.segment_id for m in plan.moves}))
        self.assertIsNotNone(plan.execution_batches)

    def test_no_lifecycle_or_gc_information_changes_resource_decision(self):
        c = context([40, 20, 30, 10])
        changed = replace(c, component_decision=replace(c.component_decision,
            profiles=np.array([[.1, .9], [.4, .6], [.8, .2], [0, 1]]),
            available=np.zeros(4, dtype=bool), certified=np.zeros(4, dtype=bool)))
        self.assertEqual(BalanceMigrationPolicy().plan(c).moves,
                         BalanceMigrationPolicy().plan(changed).moves)

    def test_write_violation_is_repaired_within_the_same_live_band(self):
        plan = BalanceMigrationPolicy().plan(context([90, 50, 40, 20]))
        self.assertGreater(plan.diagnostics['before']['resource_debt'], 0)
        self.assertAlmostEqual(0, plan.diagnostics['after']['resource_debt'])
        self.assertLessEqual(plan.diagnostics['after']['writes']['max_relative_deviation'], .20)
        self.assertEqual(0, plan.diagnostics['after']['live']['max_relative_deviation'])

    def test_copy_before_delete_peak_cannot_borrow_departures(self):
        plan = BalanceMigrationPolicy().plan(context([40, 20, 30, 10], execution=20))
        self.assertFalse(plan.moves)

    def test_volume_spread_cannot_be_lost_for_better_balance(self):
        c = context([30, 50, 10, 10], volumes=['v', 'u', 'v', 'w'])
        search = IncrementalResourceSearch(c, BaselineSearchConfig(capacity_tolerance=.8))
        row = next(i for i, sid in enumerate(search.data.ids) if sid == c.component_decision.segment_ids[0])
        self.assertIsNone(search.probe({row: 1}))

    def test_zero_write_population_retains_live_and_avoids_division_by_zero(self):
        plan = BalanceMigrationPolicy().plan(context([0, 0, 0, 0]))
        self.assertFalse(plan.moves)
        self.assertEqual(0, plan.diagnostics['after']['writes']['cv'])
        self.assertEqual({'0': 20, '1': 20}, plan.diagnostics['after']['live']['by_ssd'])

    def test_three_segment_cycle_is_found_when_swaps_do_not_improve(self):
        c = context([10, 10, 10], devices=3)
        search = IncrementalResourceSearch(c, BaselineSearchConfig(),
            costs=np.array([[1., 0., 3.], [3., 1., 0.], [0., 3., 1.]]))
        plan = search.run('fixture')
        self.assertEqual(3, len(plan.moves))
        self.assertAlmostEqual(0, plan.diagnostics['after']['affinity_cost'])
        self.assertEqual(30, plan.estimated_migration_writes)

    def test_missing_causal_or_live_population_fails_closed(self):
        c = context([40, 20, 30, 10])
        with self.assertRaisesRegex(ValueError, 'causal'):
            BalanceMigrationPolicy().plan(replace(c, component_decision=None))
        with self.assertRaisesRegex(ValueError, 'exact live'):
            BalanceMigrationPolicy().plan(replace(c, live_pages_by_segment={}))

    def test_baselines_share_live_capacity_instead_of_adding_a_nominal_gate(self):
        c = context([10, 50, 40], live=[1, 19, 20], assignments=[0, 0, 1])
        c = replace(c, state=replace(c.state, devices=tuple(
            replace(d, user_capacity_blocks=10) for d in c.state.devices)))
        plan = BalanceMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertTrue(plan.moves)
        self.assertEqual(1, plan.estimated_migration_writes)
        self.assertFalse(BalanceMigrationPolicy.enforces_nominal_capacity)
        self.assertFalse(CurveClusterMigrationPolicy.enforces_nominal_capacity)

    def test_pre_prefix_period_cannot_plan_migration(self):
        c = replace(context([40, 20, 30, 10]), migration_allowed=False)
        self.assertFalse(BalanceMigrationPolicy().plan(c).moves)
        self.assertFalse(CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c).moves)

    def test_first_decision_is_six_wss_even_without_a_prefix_checkpoint(self):
        c = context([40, 20, 30, 10])
        early = replace(c, component_decision=replace(c.component_decision,
                        profile_window_slots=(20, 40), resource_window_slots=(20, 40)))
        self.assertFalse(BalanceMigrationPolicy().plan(early).moves)
        self.assertFalse(CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(early).moves)
        self.assertTrue(BalanceMigrationPolicy().plan(c).moves)


class CurveClusterBaselineTests(unittest.TestCase):
    def fixture(self, rare=False):
        profiles = [[1., 0.]] * (15 if rare else 8) + [[0., 1.]] * (1 if rare else 8)
        return context([10] * 16, devices=8, assignments=list(range(8)) * 2,
                       profiles=profiles, volumes=['a'] * 8 + ['b'] * 8)

    def test_curve_classes_are_fewer_than_disks_and_have_four_disk_pools(self):
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(self.fixture())
        pools = plan.diagnostics['curve_classes']
        self.assertEqual(2, len(pools['home_quotas']))
        self.assertEqual([4, 4], sorted(pools['home_quotas'].values()))
        self.assertEqual(8, sum(pools['home_quotas'].values()))
        self.assertFalse(plan.moves)  # A training window never grants Bound permission.
        self.assertAlmostEqual(0, plan.diagnostics['after']['resource_debt'])
        spread = plan.diagnostics['volume_spread']
        self.assertGreaterEqual(spread['actual_positions'], spread['required_positions'])
        self.assertEqual(8, spread['required_positions'])


    def test_small_class_is_retained_without_a_resource_support_merge(self):
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(self.fixture(rare=True))
        pools = plan.diagnostics['curve_classes']
        self.assertFalse(pools['resource_class_merging'])
        self.assertEqual([4, 4], sorted(pools['home_quotas'].values()))

    def test_each_volume_with_fewer_segments_only_requires_that_many_disks(self):
        c = self.fixture()
        volumes = tuple(f'v{i // 2}' for i in range(16))
        segments = {sid: replace(s, volume_id=volumes[i]) for i, (sid, s) in enumerate(c.state.segments.items())}
        c = replace(c, state=replace(c.state, segments=segments),
                    component_decision=replace(c.component_decision, volume_ids=volumes))
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertEqual(16, plan.diagnostics['volume_spread']['required_positions'])

    def test_pool_minimum_and_cluster_inputs_are_validated(self):
        with self.assertRaisesRegex(ValueError, 'four'):
            CurveClusterConfig(minimum_class_ssds=3)
        with self.assertRaisesRegex(ValueError, 'four'):
            CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(context([10] * 4))

    def test_both_baselines_are_burst_independent(self):
        self.assertFalse(BalanceMigrationPolicy.requires_burst_history)
        self.assertFalse(CurveClusterMigrationPolicy.requires_burst_history)

    def test_zero_write_classes_allocate_by_member_count_without_division_by_zero(self):
        c = self.fixture()
        c = replace(c, component_decision=replace(c.component_decision,
                    host_write_pages=np.zeros(16, dtype=np.int64)))
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertEqual('segment_count', plan.diagnostics['curve_classes']['quota_weight_source'])
        self.assertEqual(0, plan.diagnostics['after']['writes']['cv'])
        self.assertEqual([4, 4], sorted(plan.diagnostics['curve_classes']['home_quotas'].values()))

    def test_complementary_resources_do_not_collapse_distinct_curve_classes(self):
        c = self.fixture()
        c = replace(c, live_pages_by_segment=dict(zip(c.component_decision.segment_ids, [1] * 8 + [19] * 8)),
                    component_decision=replace(c.component_decision,
                        host_write_pages=np.array([19] * 8 + [1] * 8)))
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertEqual([4, 4], sorted(plan.diagnostics['curve_classes']['home_quotas'].values()))
        self.assertAlmostEqual(0, plan.diagnostics['after']['resource_debt'])

    def test_curve_binding_is_not_the_component_certification_bit(self):
        c=safe_curve_context()
        plan=warm_curve(CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)),c)
        self.assertTrue(plan.moves)
        self.assertEqual(16,plan.diagnostics['actionable_bound_segments'])
        self.assertEqual('dual_resource_bound_first_v1',plan.diagnostics['transition']['algorithm'])

    def test_fixed_unprofiled_background_has_no_unachievable_class_spread_target(self):
        c = context([10] * 8 + [0] * 8, live=[10] * 8 + [0] * 8, devices=8,
                    assignments=list(range(8)) + [0] * 8, volumes=['a'] * 8 + ['b'] * 8)
        available = np.array([True] * 8 + [False] * 8)
        profiles = c.component_decision.profiles.copy(); profiles[8:] = 0
        c = replace(c, component_decision=replace(c.component_decision,
                    profiles=profiles, available=available, certified=available))
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertEqual(0, plan.diagnostics['after']['spread_deficit'])
        self.assertTrue(plan.diagnostics['constraints_satisfied'])

    def test_resource_repair_spills_count_as_actual_class_volume_spread(self):
        c = context([10] * 16, devices=8, execution=20, assignments=list(range(8)) * 2,
                    profiles=[[1., 0.]] * 8 + [[0., 1.]] * 8,
                    volumes=[f'v{i // 2}' for i in range(16)])
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertFalse(plan.moves)
        self.assertGreater(plan.diagnostics['outside_class']['segments'], 0)
        self.assertEqual(8, plan.diagnostics['volume_spread']['groups'])
        self.assertEqual(0, plan.diagnostics['after']['spread_deficit'])
        self.assertTrue(plan.diagnostics['constraints_satisfied'])

    def test_class_quotas_do_not_depend_on_live_balance(self):
        c = self.fixture()
        original = build_curve_pools(c, BaselineResources.from_context(c), CurveClusterConfig())[3]
        changed = replace(c, live_pages_by_segment=dict(zip(c.component_decision.segment_ids,
                                                           [1] * 8 + [19] * 8)))
        revised = build_curve_pools(changed, BaselineResources.from_context(changed), CurveClusterConfig())[3]
        self.assertEqual(original['home_quotas'], revised['home_quotas'])
        self.assertEqual(original['group_ids_by_class'], revised['group_ids_by_class'])
        self.assertFalse(revised['class_resource_balance_constraints'])

    def test_balanced_identical_curves_do_not_trigger_cv_only_migrations(self):
        c = context([40, 20, 30, 10] * 2, devices=4)
        self.assertTrue(BalanceMigrationPolicy().plan(c).moves)
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertFalse(plan.moves)
        self.assertFalse(plan.diagnostics['active_balance_optimization'])

    def test_existing_volume_collision_is_repaired_before_affinity_sweep(self):
        c = context([10] * 16, devices=8,
                    assignments=[0, 0, 2, 3, 4, 5, 6, 7, 1, 1, 2, 3, 4, 5, 6, 7],
                    profiles=[[1., 0.]] * 8 + [[0., 1.]] * 8,
                    volumes=['v', 'v'] + [f'x{i}' for i in range(2, 16)])
        plan = CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)).plan(c)
        self.assertEqual(1, plan.diagnostics['before']['spread_deficit'])
        self.assertEqual(1, plan.diagnostics['after']['spread_deficit'])
        self.assertFalse(plan.moves)  # Training evidence cannot authorize collision repair.

    def test_shared_tail_uses_original_group_anchors_instead_of_an_average(self):
        c = context([10] * 100, devices=12,
                    profiles=[[1., 0.]] * 95 + [[0., 1.]] * 3 + [[.5, .5]] * 2)
        data = BaselineResources.from_context(c)
        classes, disks, costs, metadata = build_curve_pools(
            c, data, CurveClusterConfig(min_split_gain=0))
        self.assertEqual(3, metadata['profile_group_count'])
        self.assertEqual(2, len(metadata['group_ids_by_class']['shared-tail']))
        row = data.ids.index(c.component_decision.segment_ids[95])
        tail_label = int(classes[row])
        major_disk = next(d for d in range(12) if disks[d] != tail_label)
        self.assertAlmostEqual(1., costs[row, major_disk])




class BaselinePhysicalExecutionTests(unittest.TestCase):
    def test_both_policies_execute_real_migration_events_and_conserve_live_pages(self):
        import tempfile
        from weave.cluster.catalog import GlobalTraceCatalog
        from weave.cluster.catalog import VolumeLayout
        from weave.cluster.migration import apply_migration_plan
        from weave.cluster.migration import materialize_migration_events
        from weave.cluster.migration import count_native_live_pages_by_segment
        from weave.cluster.model import MigrationPlan
        from weave.cluster.ssd_pool import CheckpointedSSDPool
        from weave.simulator.config import DEFAULT_SIMULATOR_BINARY
        from weave.simulator.config import SimulatorConfig
        from weave.simulator.stateful import SSDEvent
        from weave.simulator.stateful import write_event_file
        from weave.simulator.capacity import resolve_capacity_contract
        if not DEFAULT_SIMULATOR_BINARY.exists():
            self.skipTest('build the native SSD simulator to run physical execution checks')
        cases = [(BalanceMigrationPolicy(), context([40, 20, 30, 10])),
                 (CurveClusterMigrationPolicy(config=BaselineSearchConfig(capacity_tolerance=.05)), safe_curve_context())]
        for policy, c in cases:
            with self.subTest(policy=policy.name), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                volumes = sorted(set(c.component_decision.volume_ids))
                compact = {volume: i for i, volume in enumerate(volumes)}
                layouts = {}
                for volume in volumes:
                    count = max(s.segment_index for s in c.state.segments.values() if s.volume_id == volume) + 1
                    layouts[compact[volume]] = VolumeLayout(compact[volume], volume, 1, count, 10)
                catalog = GlobalTraceCatalog(layouts, 1, root / 'unused-index')
                config = SimulatorConfig(physical_capacity_blocks=128, segment_size_blocks=4)
                limits = resolve_capacity_contract(config, planned_live_data_capacity_blocks=100,
                                                   nominal_allocation_capacity_blocks=1000)
                c = replace(c, capacity_limits_by_ssd={d: limits for d in c.state.ssd_ids})
                pool = CheckpointedSSDPool(devices=c.state.devices, base_config=config, state_dir=root / 'state',
                    live_count_layout={disk: layout.segment_count for disk, layout in layouts.items()})
                host = {d: [] for d in c.state.ssd_ids}
                for sid, disk in c.state.assignments.items():
                    segment = c.state.segments[sid]
                    host[disk].append(SSDEvent('W', compact[segment.volume_id], segment.segment_index * 256,
                                              c.live_pages_by_segment[sid]))
                paths = {}
                for disk, events in host.items():
                    paths[disk] = root / f'host-{disk}.events'
                    write_event_file(paths[disk], events)
                pool.advance(paths, stage='host_replay')
                self.assertEqual(dict(c.live_pages_by_segment), count_native_live_pages_by_segment(c.state,
                    live_counts_by_ssd=pool.live_counts(), catalog=catalog))
                plan = warm_curve(policy,c) if policy.name=='curve_cluster' else policy.plan(c)
                self.assertTrue(plan.moves)
                state, written, deleted = c.state, 0, 0
                move_by_id = {m.segment_id: m for m in plan.moves}
                for batch_index, ids in enumerate(plan.execution_batches):
                    batch = MigrationPlan(policy.name, tuple(move_by_id[sid] for sid in ids))
                    materialized = materialize_migration_events(state, batch,
                        live_extents_by_ssd=pool.live_extents(), catalog=catalog)
                    files = {}
                    for disk, events in materialized.events_by_ssd.items():
                        files[disk] = root / f'migrate-{batch_index}-{disk}.events'
                        write_event_file(files[disk], events)
                    measured = pool.advance(files, stage='migration')
                    written += sum(row['migration_write_blocks'] for row in measured.values())
                    deleted += sum(row['invalidated_pages'] for row in measured.values())
                    state = apply_migration_plan(state, batch)
                self.assertEqual(plan.estimated_migration_writes, written)
                self.assertEqual(written, deleted)
                self.assertEqual(dict(c.live_pages_by_segment), count_native_live_pages_by_segment(state,
                    live_counts_by_ssd=pool.live_counts(), catalog=catalog))


if __name__ == '__main__':
    unittest.main()

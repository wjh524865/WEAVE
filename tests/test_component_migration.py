from __future__ import annotations

import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

import numpy as np

from weave.cluster.policies.migration import MigrationContext
from weave.migrator import ComponentMigrationConfig, ComponentMigrationPlanner
from weave.migrator.placement import ComponentRoleDeployment, NEUTRAL_ROLE_ID, deploy_component_roles, role_structure_fingerprint
from weave.profiler import ComponentDecisionSnapshot
from weave.roles import NeutralDemand, RoleCatalog, RoleDefinition, RoleGenerationConfig
from weave.cluster.state import ClusterState
from weave.placement.model import SSDDeviceSpec, SegmentSpec
from weave.simulator.capacity import SSDCapacityContract




def _catalog_with_neutral(
    *, device_count: int, specialized: int, snapshot_id: str = "neutral-window-2"
) -> RoleCatalog:
    config = RoleGenerationConfig(
        minimum_compatibility=0.50,
        minimum_core_quality=0.70,
    )
    role = RoleDefinition(
        role_id="role-a",
        display_id="A",
        candidate_index=0,
        signature_mask=1,
        component_indices=(0,),
        device_count=specialized,
        host_write_share=specialized / device_count,
        live_share=specialized / device_count,
        core_quality=1.0,
        seed_curve=(1.0, 0.0),
        realized_curve=(1.0, 0.0),
    )
    neutral_count = device_count - specialized
    return RoleCatalog(
        schema="component-role-catalog-v1",
        backend="component_roles",
        status="specialized_supply",
        snapshot_id=snapshot_id,
        representation_id="two-component",
        component_labels=("a", "b"),
        device_count=device_count,
        config=config,
        atoms=(),
        candidates=(),
        roles=(role,),
        neutral=NeutralDemand(
            neutral_count,
            neutral_count / device_count,
            neutral_count / device_count,
            (0.5, 0.5),
        ),
        candidate_device_counts=(specialized,),
        type_allocations=(),
        objective=0.0,
        solver={"status": "fixture"},
        verification={"status": "verified"},
    )



def _context(*, ssd_ids=(0, 1), certified=False, profiles=None):
    segments = tuple(SegmentSpec(volume_id=f"v{i}", segment_index=0,
        temp_path=Path(f"/synthetic/v{i}"), allocated_capacity_blocks=10) for i in range(4))
    ids = tuple(s.stable_id for s in segments)
    state = ClusterState(tuple(SSDDeviceSpec(d, 30, 40) for d in ssd_ids),
        {s.stable_id: s for s in segments}, dict(zip(ids, [ssd_ids[0]] * 2 + [ssd_ids[1]] * 2)))
    profiles = np.array([[.9, .1], [.1, .9], [.9, .1], [.1, .9]]) if profiles is None else np.asarray(profiles)
    decision = ComponentDecisionSnapshot(snapshot_id="decision-1", representation_id="two-component",
        component_labels=("a", "b"), segment_ids=ids, volume_ids=tuple(s.volume_id for s in segments),
        profiles=profiles, host_write_pages=np.array([5]*4), available=np.ones(4, dtype=bool),
        certified=np.full(4, certified), shared_mass=np.full(4, .8),
            profile_window_slots=(20, 40), resource_window_slots=(20, 40))
    catalog = _catalog_with_neutral(device_count=2, specialized=1)
    context = MigrationContext(state=state, live_pages_by_segment=dict.fromkeys(ids, 5),
        capacity_limits_by_ssd={d: SSDCapacityContract(30, 20, 16, 20) for d in ssd_ids},
        role_catalog=catalog, component_decision=decision, migration_allowed=True, epoch_index=2)
    planner = ComponentMigrationPlanner(ComponentMigrationConfig(solver_time_limit_seconds=2,
        reference_time_limit_seconds=10, subset_time_limit_seconds=5))
    planner.deployment = ComponentRoleDeployment(role_structure_fingerprint(catalog),
        {ssd_ids[0]: "role-a", ssd_ids[1]: NEUTRAL_ROLE_ID}, 0)
    return context, planner


def _commit(context, planner, plan):
    from weave.cluster.migration import apply_migration_plan, build_migration_batches
    schedule=build_migration_batches(context.state,plan,live_pages_by_segment=context.live_pages_by_segment,
        execution_limits_by_ssd={d:c.execution_pages for d,c in context.capacity_limits_by_ssd.items()},
        planned_limits_by_ssd={d:c.planned_pages for d,c in context.capacity_limits_by_ssd.items()},enforce_nominal_capacity=False)
    assert not schedule.delayed_moves
    state=context.state
    for batch in schedule.batches:
        state=apply_migration_plan(state,batch);planner.commit_moves(batch.moves,state=state,timestamp_us=1)
    return replace(context,state=state)


class ComponentMigrationPlannerTest(unittest.TestCase):
    def test_total_score_is_shared_by_solver_acceptance_and_wave_commit(self):
        context,planner=_context()
        planner.neutral_affinity=.5
        plan=planner.plan(context);diag=plan.diagnostics
        self.assertEqual('reference_total_affinity',diag['score_constraint_mode'])
        self.assertAlmostEqual(diag['required_score_pages'],.95*diag['reference_score_pages'])
        self.assertEqual(2,len(plan.moves))
        context=_commit(context,planner,plan)
        self.assertEqual(planner.deployment.structure_fingerprint,planner._completed_structure)
        later=replace(context,component_decision=replace(context.component_decision,snapshot_id='decision-2'),epoch_index=3)
        maintenance=planner.plan(later)
        self.assertEqual('certified_maintenance',maintenance.diagnostics['phase'])
        self.assertEqual(0,maintenance.diagnostics['candidate_segments'])
        self.assertFalse(maintenance.moves)

    def test_mature_uncertified_initial_formation_uses_total_score(self):
        context,planner=_context();plan=planner.plan(context)
        self.assertEqual('initial_formation',plan.diagnostics['phase'])
        self.assertEqual('available',plan.diagnostics['candidate_population'])
        self.assertEqual('reference_total_affinity',plan.diagnostics['score_constraint_mode'])
        self.assertEqual(2,len(plan.moves));self.assertEqual(10,plan.diagnostics['uncertified_copy_pages'])
        self.assertGreaterEqual(plan.diagnostics['score_pages']+1e-7,.95*plan.diagnostics['reference_score_pages'])
        self.assertEqual([1.,1.],plan.diagnostics['after']['live_range_ratio'])
        self.assertIsNone(planner._completed_structure);self.assertFalse(planner._committed)

    def test_pending_plan_cannot_be_replaced_or_mistaken_for_committed(self):
        context,planner=_context();plan=planner.plan(context)
        with self.assertRaisesRegex(ValueError,'unfinished'):planner.plan(context)
        with self.assertRaisesRegex(ValueError,'committed'):planner.commit_moves(plan.moves,state=context.state,timestamp_us=1)
        self.assertIsNone(planner._completed_structure)

    def test_shared_executor_commits_then_deduplicates_snapshot(self):
        context,planner=_context();plan=planner.plan(context);context=_commit(context,planner,plan)
        self.assertEqual(planner.deployment.structure_fingerprint,planner._completed_structure)
        with patch('weave.migrator.planner.plan_affinity') as solve:
            repeated=planner.plan(context)
        solve.assert_not_called();self.assertFalse(repeated.moves)
        self.assertEqual('decision_already_committed',repeated.diagnostics['status'])
        self.assertEqual(2,repeated.diagnostics['catalog_locked_segments'])

    def test_followup_moves_only_certified_and_keeps_background(self):
        context,planner=_context();context=_commit(context,planner,planner.plan(context))
        decision=replace(context.component_decision,snapshot_id='decision-2',
            profiles=context.component_decision.profiles[:,::-1],certified=np.array([True,True,False,False]))
        later=replace(context,component_decision=decision)
        plan=planner.plan(later)
        self.assertEqual('certified_maintenance',plan.diagnostics['phase'])
        self.assertEqual('certified',plan.diagnostics['candidate_population'])
        self.assertEqual(2,plan.diagnostics['candidate_segments']);self.assertTrue(plan.moves)
        allowed=set(decision.segment_ids[:2]);self.assertTrue(all(m.segment_id in allowed for m in plan.moves))
        self.assertEqual(0,plan.diagnostics['uncertified_copy_pages'])
        final=_commit(later,planner,plan)
        for sid in decision.segment_ids[2:]:self.assertEqual(later.state.assignments[sid],final.state.assignments[sid])

    def test_unstable_background_can_stay_without_forcing_role_threshold(self):
        context,planner=_context();context=_commit(context,planner,planner.plan(context))
        decision=replace(context.component_decision,snapshot_id='unstable-2',profiles=context.component_decision.profiles[:,::-1])
        plan=planner.plan(replace(context,component_decision=decision))
        self.assertEqual('certified_maintenance',plan.diagnostics['phase']);self.assertEqual(0,plan.diagnostics['candidate_segments'])
        self.assertFalse(plan.moves);self.assertEqual('verified_resident_layout',plan.diagnostics['status'])
        self.assertLess(plan.diagnostics['after']['roles'][0]['pool_core'],.7)

    def test_zero_copy_legal_initial_layout_closes_formation(self):
        context,planner=_context(profiles=[[.9,.1],[.9,.1],[.1,.9],[.1,.9]])
        plan=planner.plan(context);self.assertFalse(plan.moves)
        self.assertEqual('zero_copy_origin_feasible',plan.diagnostics['subset']['solver_status'])
        self.assertEqual(planner.deployment.structure_fingerprint,planner._completed_structure)

    def test_failed_reference_or_pause_never_closes_formation(self):
        context,planner=_context()
        self.assertEqual('migration_paused',planner.plan(replace(context,migration_allowed=False)).diagnostics['status'])
        self.assertIsNone(planner._completed_structure)
        with patch('weave.migrator.affinity.build_reference',side_effect=RuntimeError('bounded search failed')):
            result=planner.plan(context)
        self.assertEqual('reference_not_verified',result.diagnostics['status']);self.assertFalse(result.moves)
        self.assertIsNone(planner._completed_structure)
        self.assertEqual('available',planner.plan(context).diagnostics['candidate_population'])

    def test_partial_wave_commit_does_not_open_maintenance(self):
        context,planner=_context()
        def two_waves(problem,**kwargs):
            target=np.array([0,1,0,1]);return target,[[1],[2]],{'required_score_pages':8.55,'stop':'verified_total_affinity_plan'},target
        with patch('weave.migrator.planner.plan_affinity',side_effect=two_waves):
            plan=planner.plan(context)
        by_id={m.segment_id:m for m in plan.moves};batch=tuple(by_id[s] for s in plan.execution_batches[0])
        for m in batch:context.state.assignments[m.segment_id]=m.target_ssd_id
        planner.commit_moves(batch,state=context.state,timestamp_us=1);self.assertIsNone(planner._completed_structure)
        with self.assertRaisesRegex(ValueError,'unfinished'):planner.plan(context)
        batch=tuple(by_id[s] for s in plan.execution_batches[1])
        for m in batch:context.state.assignments[m.segment_id]=m.target_ssd_id
        planner.commit_moves(batch,state=context.state,timestamp_us=1)
        self.assertEqual(planner.deployment.structure_fingerprint,planner._completed_structure)

    def test_same_structure_snapshot_refresh_keeps_certified_maintenance(self):
        context,planner=_context();context=_commit(context,planner,planner.plan(context))
        later=replace(context,role_catalog=replace(context.role_catalog,snapshot_id='catalog-3'),
            component_decision=replace(context.component_decision,snapshot_id='decision-3'))
        plan=planner.plan(later);self.assertEqual('certified_maintenance',plan.diagnostics['phase'])
        self.assertEqual(0,plan.diagnostics['candidate_segments'])

    def test_changed_dictionary_starts_a_new_mature_formation(self):
        context,planner=_context();context=_commit(context,planner,planner.plan(context))
        role=replace(context.role_catalog.roles[0],signature_mask=2,component_indices=(1,),seed_curve=(0.,1.),realized_curve=(0.,1.))
        catalog=replace(context.role_catalog,snapshot_id='changed',roles=(role,))
        later=replace(context,role_catalog=catalog,component_decision=replace(context.component_decision,snapshot_id='decision-3'))
        plan=planner.plan(later);self.assertEqual('initial_formation',plan.diagnostics['phase'])
        self.assertEqual(4,plan.diagnostics['candidate_segments'])

    def test_no_extra_pool_quota_and_current_live_is_used(self):
        context,planner=_context();problem=planner._problem_from_context(context)
        bounds=problem.resource_bands()
        for bound,expected in zip(problem.pool_bands(),bounds):np.testing.assert_array_equal(bound,expected)
        self.assertEqual([5,5,5,5],problem.live.tolist())
        self.assertEqual('derived_from_SSD_bounds',problem.summary(problem.metrics(problem.origin))['pool_constraint_mode'])

    def test_pool_path_failure_does_not_execute_full_reference(self):
        context,planner=_context()
        with patch('weave.migrator.affinity.copy_path',side_effect=RuntimeError('blocked subset')):
            plan=planner.plan(context)
        self.assertFalse(plan.moves);self.assertEqual('pool_embedding_not_verified',plan.diagnostics['status'])
        self.assertFalse(plan.diagnostics['subset_accepted'])

    def test_arbitrary_physical_ssd_ids_and_atomic_waves(self):
        context,planner=_context(ssd_ids=(5,9));plan=planner.plan(context)
        self.assertEqual({5,9},{m.target_ssd_id for m in plan.moves})
        self.assertEqual(1,len({m.diagnostics['atomic_unit_id'] for m in plan.moves}))
        _commit(context,planner,plan)

    def test_snapshot_and_resource_population_fail_closed(self):
        context,planner=_context()
        with self.assertRaisesRegex(ValueError,'representations'):
            planner.plan(replace(context,component_decision=replace(context.component_decision,representation_id='wrong')))
        with self.assertRaisesRegex(ValueError,'incomplete'):planner.plan(replace(context,live_pages_by_segment={}))

    def test_main_policy_and_run_summary_recognize_component_execution(self):
        from types import SimpleNamespace
        from weave.migrator import WeaveMigrationPolicy
        from weave.cluster.epoch import OnlineClusterRunResult
        context,planner=_context();policy=WeaveMigrationPolicy(component_planner=planner)
        plan=policy.plan(context);self.assertTrue(plan.moves);self.assertIsNone(policy.max_epoch_execution_batches)
        self.assertEqual('component_role_migration',plan.diagnostics['planning_stage'])
        run=SimpleNamespace(epochs=[SimpleNamespace(migration_plan=plan)],migration_policy='weave',migration_write_blocks=10)
        summary=OnlineClusterRunResult.migration_diagnostics_summary(run);self.assertEqual('operational',summary['outcome'])
        failed=replace(plan,moves=(),execution_batches=(),diagnostics={**plan.diagnostics,'status':'reference_not_verified'})
        run.epochs=[SimpleNamespace(migration_plan=failed)]
        self.assertEqual('not_operational',OnlineClusterRunResult.migration_diagnostics_summary(run)['outcome'])

    def test_empty_role_catalog_and_idle_window_do_not_start_solver(self):
        context,planner=_context()
        catalog=replace(context.role_catalog,roles=(),neutral=NeutralDemand(2,1.,1.,(.5,.5)),candidate_device_counts=())
        with patch('weave.migrator.planner.plan_affinity') as solve:
            plan=planner.plan(replace(context,role_catalog=catalog))
        solve.assert_not_called();self.assertEqual('no_specialized_roles',plan.diagnostics['status'])
        context,planner=_context()
        decision=replace(context.component_decision,host_write_pages=np.zeros(4,dtype=np.int64))
        with patch('weave.migrator.planner.plan_affinity') as solve:
            plan=planner.plan(replace(context,component_decision=decision))
        solve.assert_not_called();self.assertEqual('no_current_host_writes',plan.diagnostics['status'])
        self.assertIsNone(planner._completed_structure)

    def test_config_rejects_invalid_limits_and_removed_objective(self):
        for values in ({'copy_peak_fraction':0},{'copy_peak_fraction':1.1},{'solver_time_limit_seconds':0},
                       {'reference_time_limit_seconds':float('nan')},{'affinity_retention':0},{'affinity_retention':1.01},
                       {'subset_relative_mip_gap':-1},{'reference_relative_gap':1}):
            with self.assertRaises(ValueError):ComponentMigrationConfig(**values)
        with self.assertRaises(TypeError):ComponentMigrationConfig(target_core_quality=.8)


if __name__=='__main__':unittest.main()

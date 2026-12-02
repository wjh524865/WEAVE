"""baselines.curve_cluster: paper comparison implementation."""
from __future__ import annotations
from baselines.curve.grouping import AdaptiveProfileGroupBuilder
from baselines.resources import BaselineResources
from baselines.resources import BaselineSearchConfig
from typing import Callable
from baselines.capacity import CapacityLedger
from baselines.curve.write_load import CausalHostWriteWindow
from collections import Counter
from baselines.curve.catalog import CurveReferenceState
from baselines.curve.transition import IncrementalAffinityTransitionPlanner
from weave.features.lifecycle import LifecycleFeature
from weave.cluster.policies.migration.base import MigrationContext
from weave.cluster.model import MigrationPlan
from weave.cluster.policies.migration.base import MigrationPolicy
from baselines.curve.write_load import WriteLoadGuardConfig
from baselines.curve.allocation import allocate_write_weighted_homes
from baselines.curve.allocation import assign_homes_by_live_residency
import copy
from dataclasses import dataclass
from dataclasses import field
from baselines.curve.affinity import home_affinity_costs
import numpy as np
from baselines.curve.allocation import profile_group_coverage
from dataclasses import replace


@dataclass(frozen=True)
class CurveClusterConfig:
    minimum_class_ssds: int = 4
    max_profile_groups: int = 16
    min_split_gain: float = 0.05
    max_split_iterations: int = 16
    major_coverage: float = 0.95
    binding_stability_windows: int = 2
    candidate_passes: int = 2
    execution_batches: int = 2

    def __post_init__(self):
        if type(self.minimum_class_ssds) is not int or self.minimum_class_ssds < 4:
            raise ValueError('each curve class requires at least four SSDs')
        if type(self.max_profile_groups) is not int or self.max_profile_groups <= 0:
            raise ValueError('max_profile_groups must be positive')
        if not 0 < self.major_coverage <= 1:
            raise ValueError('major coverage must be in (0, 1]')
        if not 0 <= self.min_split_gain <= 1 or self.max_split_iterations <= 0:
            raise ValueError('invalid curve clustering split configuration')
        if any(type(v) is not int or v < 1 for v in (
                self.binding_stability_windows, self.candidate_passes, self.execution_batches)):
            raise ValueError('curve binding/pass/batch limits must be positive integers')


def build_curve_pools(context, resources, config):
    """Reuse adaptive geometry, major/tail selection and residency matching."""
    snapshot = context.component_decision
    rows = {sid: i for i, sid in enumerate(snapshot.segment_ids)}
    by_id = {sid: i for i, sid in enumerate(resources.ids)}
    features = {sid: LifecycleFeature(tuple(snapshot.profiles[rows[sid]]))
                for sid in resources.ids if snapshot.available[rows[sid]]}
    if not features:
        return None
    groups = AdaptiveProfileGroupBuilder(
        max_profile_groups=min(config.max_profile_groups, len(resources.ssds) // config.minimum_class_ssds),
        min_split_gain=config.min_split_gain,
        max_split_iterations=config.max_split_iterations).build_features(
            features=features,
            write_blocks_by_segment={sid: int(resources.writes[by_id[sid]]) for sid in features},
            planned_wss_by_segment={sid: int(resources.live[by_id[sid]]) for sid in features})
    major = (profile_group_coverage(groups, metric=lambda g: g.long_term_write_blocks, target=config.major_coverage)
             | profile_group_coverage(groups, metric=lambda g: g.planned_wss_blocks, target=config.major_coverage))
    classes = {g.profile_group_id: (g,) for g in groups if g.profile_group_id in major}
    tail = [g for g in groups if g.profile_group_id not in major]
    if tail:
        classes['shared-tail'] = tuple(tail)
    n = len(resources.ssds)
    class_writes = {key: sum(g.long_term_write_blocks for g in members) for key, members in classes.items()}
    class_live = {key: sum(g.planned_wss_blocks for g in members) for key, members in classes.items()}
    quota_weight_source = 'host_write_pages'
    quota_weights = class_writes
    if not any(quota_weights.values()):
        quota_weight_source = 'segment_count'
        quota_weights = {key: sum(len(g.member_ids) for g in members) for key, members in classes.items()}
    quotas = allocate_write_weighted_homes(
        {key: config.minimum_class_ssds for key in classes}, quota_weights, n)
    segment_to_group = {sid: g.profile_group_id for g in groups for sid in g.member_ids}
    group_to_class = {g.profile_group_id: key for key, members in classes.items() for g in members}
    # Physical Home matching preserves live residency only. It does not test
    # predicted class load against the resource bands or change class identities.
    homes = assign_homes_by_live_residency(
        devices=context.state.devices, assignments=context.state.assignments,
        segment_to_group=segment_to_group, group_to_class=group_to_class,
        live_pages_by_segment=context.live_pages_by_segment, home_quotas=quotas)
    labels = {key: i for i, key in enumerate(sorted(classes))}
    class_rows = np.array([labels[group_to_class[segment_to_group[sid]]] if sid in segment_to_group else -1
                           for sid in resources.ids], dtype=np.int64)
    class_disks = np.empty(n, dtype=np.int64)
    for key, disks in homes.items():
        for disk in disks:
            class_disks[resources.ssds.index(disk)] = labels[key]
    costs = home_affinity_costs(
        segment_ids=resources.ids, ssd_ids=resources.ssds, movable=class_rows >= 0,
        features_by_segment=features,
        home_class_by_ssd={ssd: key for key, devices in homes.items() for ssd in devices},
        prototypes_by_class={key: tuple(g.prototype for g in members) for key, members in classes.items()})
    return class_rows, class_disks, costs, {
        'profile_group_count': len(groups), 'initial_placement_class_count': len(classes),
        'placement_class_count': len(classes), 'resource_class_merging': False,
        'minimum_class_ssds': config.minimum_class_ssds,
        'quota_weight_source': quota_weight_source,
        'home_quotas': quotas, 'homes': homes,
        'profile_groups': {g.profile_group_id: {'prototype': list(g.prototype.values),
            'segments': len(g.member_ids), 'host_write_pages': g.long_term_write_blocks,
            'live_pages': g.planned_wss_blocks, 'class_id': group_to_class[g.profile_group_id]} for g in groups},
        'class_resources': {key: {'live_pages': class_live[key], 'host_write_pages': class_writes[key],
            'segments': sum(len(g.member_ids) for g in members)} for key, members in classes.items()},
        'group_ids_by_class': {key: [g.profile_group_id for g in members] for key, members in classes.items()},
        'prototypes_by_class': {key: [list(g.prototype.values) for g in members] for key, members in classes.items()},
        'home_assignment': 'maximum_retained_live_only',
        'geometry_cost': 'exp0030_excess_rms_to_closest_constituent_anchor',
        'class_resource_balance_constraints': False,
        'geometry_weights': 'one_per_available_segment',
        'resource_repair': 'elastic_cross_class_receivers_under_shared_per_ssd_limits',
        'catalog_policy': 'initialize_once_then_frozen_centers_classes_quotas_and_homes'}


@dataclass
class CurveClusterMigrationPolicy(MigrationPolicy):
    config: BaselineSearchConfig = field(default_factory=BaselineSearchConfig)
    clustering: CurveClusterConfig = field(default_factory=CurveClusterConfig)
    name: str = 'curve_cluster'
    requires_profiles: bool = True
    requires_live_page_costs: bool = True
    requires_capacity_limits: bool = True
    enforces_nominal_capacity: bool = False
    _catalog: CurveReferenceState | None = field(default=None, init=False, repr=False)
    _round: dict | None = field(default=None, init=False, repr=False)
    _foreign: dict = field(default_factory=dict, init=False, repr=False)
    progress_callback: Callable | None = field(default=None,repr=False)

    @property
    def max_epoch_execution_batches(self):
        return self.clustering.execution_batches

    def _ledger(self, context):
        return CapacityLedger(state=context.state, live=context.live_pages_by_segment,
            limits=context.capacity_limits_by_ssd, capacity_tolerance=self.config.capacity_tolerance)

    def _write_window(self, context):
        snap = context.component_decision
        return CausalHostWriteWindow(dict(zip(snap.segment_ids, map(int, snap.host_write_pages))),
                                     snap.resource_window_slots, context.decision_timestamp_us)

    def _direct(self, context, affinity, *, stage='bound', offset=0, batches=None):
        return IncrementalAffinityTransitionPlanner(max_candidate_passes=self.clustering.candidate_passes,
            max_execution_batches=self.clustering.execution_batches if batches is None else batches,
            progress_callback=self.progress_callback).plan(
                state=context.state, curve_state=self._catalog, affinity_plan=affinity,
                live_pages_by_segment=context.live_pages_by_segment, write_window=self._write_window(context),
                write_load_config=WriteLoadGuardConfig(capacity_tolerance=self.config.capacity_tolerance,
                                                     write_tolerance=self.config.write_tolerance),
                capacity_ledger=self._ledger(context), candidate_segment_ids=(self._catalog.actionable_bound
                    if stage=='bound' else self._catalog.qualified_tentative), evidence_stage=stage,
                execution_batch_offset=offset, protected_residence_by_segment={sid: target
                    for sid, (cid, target) in self._foreign.items()
                    if context.state.assignments.get(sid)==target
                    and self._class(sid)==cid})

    def _class(self, sid):
        item = self._catalog.segments.get(sid)
        if item is None:
            return None
        binding = item.retention_binding
        group = binding.group if binding.state=='Bound' else binding.candidate
        return self._catalog.profile_groups[group].placement_class_id if group is not None else None

    def _summary(self, context, moves=()):
        data = BaselineResources.from_context(context)
        mapping = dict(context.state.assignments)
        mapping.update({m.segment_id:m.target_ssd_id for m in moves})
        index = {d:i for i,d in enumerate(data.ssds)}
        loads = np.zeros((len(data.ssds),2),dtype=np.int64)
        np.add.at(loads, [index[mapping[sid]] for sid in data.ids], np.column_stack((data.live,data.writes)))
        result = {}
        debt = 0.
        for column, name, tolerance in [(0,'live',self.config.capacity_tolerance),(1,'writes',self.config.write_tolerance)]:
            values=loads[:,column];mean=float(values.mean());ratios=values/mean if mean else np.ones(len(values))
            result[name]={'by_ssd':{str(d):int(values[i]) for i,d in enumerate(data.ssds)},
                          'cv':float(np.std(ratios)), 'max_relative_deviation':float(np.max(np.abs(ratios-1)))}
            debt += float(np.maximum(np.abs(ratios-1)-tolerance,0).sum())
        cids = {sid:self._class(sid) for sid in data.ids}
        homes = self._catalog.home_class_by_ssd
        groups = Counter((data.volume[i],cids[sid]) for i,sid in enumerate(data.ids) if cids[sid] is not None)
        occupied = Counter((data.volume[i],cids[sid],mapping[sid]) for i,sid in enumerate(data.ids) if cids[sid] is not None)
        required=actual=satisfied=deficit=0
        for (volume,cid),count in groups.items():
            target=min(count,len(self._catalog.classes[cid].home_ssd_ids))
            spread=sum(occupied[volume,cid,d]>0 for d in data.ssds)
            required+=target;actual+=spread;satisfied+=min(target,spread);deficit+=max(0,target-spread)
        outside=[i for i,sid in enumerate(data.ids) if cids[sid] is not None and homes[mapping[sid]]!=cids[sid]]
        result.update(resource_debt=debt,spread_deficit=deficit)
        return result, {'groups':len(groups),'required_positions':required,'actual_positions':actual,
                        'satisfied_positions':satisfied,'scope':'same_volume_same_frozen_placement_class_actual_ssds'}, {
                            'segments':len(outside),'host_write_pages':int(data.writes[outside].sum()),
                            'live_pages':int(data.live[outside].sum())}

    def _decorate(self, context, plan, *, stage='bound'):
        before,_,_=self._summary(context)
        after,spread,outside=self._summary(context,plan.moves)
        return MigrationPlan(self.name,plan.moves,{'before':before,'after':after,
            'algorithm':'frozen_curve_dual_resource_bound_first_v4',
            'reference_algorithm':'dual_resource_bound_first_v1', 'reference_commit':'3e88aac',
            'curve_classes':copy.deepcopy(self._catalog.metadata),
            'structure_fingerprint':self._catalog.structure_fingerprint,
            'training_window_slots':list(self._catalog.training_window),
            'snapshot_id':context.component_decision.snapshot_id,
            'representation_id':context.component_decision.representation_id,
            'binding_counts':dict(Counter(s.evidence_state.value for s in self._catalog.segments.values())),
            'actionable_bound_segments':len(self._catalog.actionable_bound),
            'qualified_tentative_segments':len(self._catalog.qualified_tentative),
            'movable_population':'frozen_nearest_group_binding_not_component_certification',
            'volume_spread':spread,'outside_class':outside,
            'constraints_satisfied':after['resource_debt']<=1e-10 and after['spread_deficit']==0,
            'active_balance_optimization':False,'evidence_stage':stage,
            'transition':plan.diagnostics},plan.execution_batches)

    def plan(self, context: MigrationContext) -> MigrationPlan:
        self._round=None
        resources = BaselineResources.from_context(context)
        if len(resources.ssds) < self.clustering.minimum_class_ssds:
            if not self.config.migration_is_due(context):
                return MigrationPlan(self.name, diagnostics={'skipped':'migration_not_yet_allowed'})
            raise ValueError('curve clustering requires at least four SSDs')
        if self._catalog is None:
            pools=build_curve_pools(context,resources,self.clustering)
            if pools is None:
                return MigrationPlan(self.name,diagnostics={'skipped':'no_available_profiles'})
            self._catalog=CurveReferenceState.from_pools(context.component_decision,pools[3])
        if set(resources.ssds)!=set(self._catalog.home_class_by_ssd):
            raise ValueError('frozen curve Home devices changed')
        self._catalog.observe(context.component_decision,required=self.clustering.binding_stability_windows)
        if not self.config.migration_is_due(context):
            empty=self._decorate(context,MigrationPlan(self.name,execution_batches=()))
            empty.diagnostics['skipped']='migration_not_yet_allowed'
            return empty
        affinity=self._catalog.affinity(context.component_decision)
        result=self._decorate(context,self._direct(context,affinity))
        self._round={'context':context,'affinity':affinity}
        return result

    def commit_moves(self,moves,*,state,timestamp_us):
        for move in moves:
            if state.assignments.get(move.segment_id)!=move.target_ssd_id:
                raise ValueError('curve residence requires an actually committed move')
            cid=self._class(move.segment_id)
            if self._catalog.home_class_by_ssd[move.target_ssd_id]!=cid:
                self._foreign[move.segment_id]=(cid,move.target_ssd_id)
            else:
                self._foreign.pop(move.segment_id,None)

    def plan_continuation(self,*,state,timestamp_us,completed_plan):
        saved,self._round=self._round,None
        if saved is None:
            return None
        original=saved['context']
        if timestamp_us!=original.decision_timestamp_us:
            raise ValueError('curve follow-up changed its decision boundary')
        expected=dict(original.state.assignments)
        expected.update({m.segment_id:m.target_ssd_id for m in completed_plan.moves})
        if expected!=dict(state.assignments):
            raise ValueError('Tentative repair requires every Bound move to be committed')
        context=replace(original,state=state)
        remaining=self.clustering.execution_batches-len(completed_plan.execution_batches or ())
        stats,_,_=self._summary(context)
        loads=list(stats['writes']['by_ssd'].values())
        mean=sum(loads)/len(loads)
        severe=bool(self._ledger(context).unresolved()) or any(v>mean*(1+self.config.write_tolerance) for v in loads)
        reason=('no_severe_residual_load' if not severe else 'no_qualified_tentative' if not self._catalog.qualified_tentative
                else 'execution_batch_budget_exhausted' if remaining<=0 else None)
        if reason:
            completed_plan.diagnostics['tentative_followup']={'status':reason}
            return None
        return self._decorate(context,self._direct(context,saved['affinity'],stage='tentative',
            offset=len(completed_plan.execution_batches or ()),batches=remaining),stage='tentative')

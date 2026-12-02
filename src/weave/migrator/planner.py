"""Online adaptation and successful-wave state for total-affinity planning."""
from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from weave.cluster.model import MigrationMove, MigrationPlan
from weave.cluster.policies.migration.base import MigrationContext
from weave.migrator.affinity import plan_affinity
from weave.migrator.affinity_reference import score
from weave.migrator.model import AffinityPlacementProblem, ComponentMigrationConfig
from weave.migrator.placement import ComponentRoleDeployment, deploy_component_roles
from weave.migrator.waves import validate_copy_waves


@dataclass
class ComponentMigrationPlanner:
    """Form once per deployed role structure; maintain with certified residents."""

    config: ComponentMigrationConfig = field(default_factory=ComponentMigrationConfig)
    progress_callback: Callable[[dict], None] | None = field(default=None, repr=False)
    neutral_affinity: float = 0.5
    deployment: ComponentRoleDeployment | None = field(default=None, init=False)
    _snapshot_id: str | None = field(default=None, init=False, repr=False)
    _completed_snapshot: str | None = field(default=None, init=False, repr=False)
    _completed_structure: str | None = field(default=None, init=False, repr=False)
    _active_structure: str | None = field(default=None, init=False, repr=False)
    _committed: set[str] = field(default_factory=set, init=False, repr=False)
    _pending_waves: list[tuple[str, ...]] = field(default_factory=list, init=False, repr=False)
    _pending_destinations: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _problem: AffinityPlacementProblem | None = field(default=None, init=False, repr=False)
    _required_score: float = field(default=0., init=False, repr=False)
    _committed_wave_count: int = field(default=0, init=False, repr=False)
    _prepared_initial: bool = field(default=True, init=False, repr=False)

    def _report(self, event):
        if self.progress_callback is not None:
            self.progress_callback({**event, 'decision_snapshot_id': self._snapshot_id})

    def commit_moves(self, moves: Sequence[MigrationMove], *, state, timestamp_us: int):
        del timestamp_us
        observed = tuple(move.segment_id for move in moves)
        if (self._committed_wave_count >= len(self._pending_waves)
                or observed != self._pending_waves[self._committed_wave_count]):
            raise ValueError('component commit differs from its verified copy wave')
        for move in moves:
            if (move.segment_id in self._committed
                    or self._pending_destinations.get(move.segment_id) != move.target_ssd_id
                    or state.assignments.get(move.segment_id) != move.target_ssd_id):
                raise ValueError('component move was not uniquely committed at its planned destination')
        self._committed.update(observed)
        self._committed_wave_count += 1
        if self._committed_wave_count == len(self._pending_waves):
            p = self._problem
            index = {ssd: i for i, ssd in enumerate(p.ssd_ids)}
            mapping = np.asarray([index[state.assignments[s]] for s in p.segment_ids])
            valid, _, reasons = p.validate(mapping, ())
            if not valid or score(p, mapping) + 1e-6 * max(p.host.mean(), 1) < self._required_score:
                raise RuntimeError('committed affinity layout failed terminal validation: ' + ','.join(reasons))
            # Planning alone never closes formation. All physical waves must
            # have succeeded, including their final mapping publication.
            self._completed_structure = self._active_structure
            self._completed_snapshot = self._snapshot_id

    def abandon_plan(self, *, reason: str) -> None:
        """Release an unfinished asynchronous plan without certifying formation.

        Physical successes remain in the caller's actual mapping. No rollback
        is invented, and the next plan must use a fresh decision snapshot.
        """
        if not reason:
            raise ValueError('abandoning a plan requires an explicit reason')
        if self._completed_snapshot == self._snapshot_id:
            # A zero-move proof can be rejected before the runtime accepts it.
            self._completed_structure = self._completed_snapshot = None
        self._pending_waves.clear()
        self._pending_destinations.clear()
        self._committed_wave_count = 0
        self._report({'event': 'physical_plan_abandoned', 'reason': reason,
                      'physically_committed_segments': len(self._committed)})

    def prepare_snapshot(self, *, snapshot_id: str, structure_fingerprint: str) -> bool:
        """Open one immutable planning snapshot and return whether it is formation.

        Role adapters call this before compiling their placement problem.  The
        physical-wave state remains centralized here, so a curve role adapter
        cannot silently replace an unfinished verified plan.
        """
        if not snapshot_id or not structure_fingerprint:
            raise ValueError('affinity planning requires snapshot and structure identities')
        if self._committed_wave_count < len(self._pending_waves):
            raise ValueError('unfinished verified copy waves cannot be replaced by replanning')
        if self._snapshot_id != snapshot_id:
            self._snapshot_id = snapshot_id
            self._committed.clear()
        self._pending_waves.clear()
        self._pending_destinations.clear()
        self._committed_wave_count = 0
        if self._active_structure is not None and self._active_structure != structure_fingerprint:
            self._completed_structure = None
            self._completed_snapshot = None
        self._active_structure = structure_fingerprint
        return self._completed_structure != structure_fingerprint

    def _problem_from_context(self, context):
        catalog, decision, state = context.role_catalog, context.component_decision, context.state
        if (catalog is None or catalog.backend != 'component_roles'
                or catalog.verification.get('status') != 'verified'):
            raise ValueError('component planning requires an independently verified role catalog')
        if decision is None or set(decision.segment_ids) != set(state.assignments):
            raise ValueError('component decision must cover the exact resident population')
        if (catalog.representation_id != decision.representation_id
                or tuple(catalog.component_labels) != decision.component_labels):
            raise ValueError('component decision and catalog use different representations')
        if context.live_pages_by_segment is None or context.capacity_limits_by_ssd is None:
            raise ValueError('component planning requires exact live pages and P/E contracts')
        ids = decision.segment_ids
        ssds = tuple(sorted(state.ssd_ids)); indexes = {ssd: i for i, ssd in enumerate(ssds)}
        if set(context.capacity_limits_by_ssd) != set(ssds):
            raise ValueError('component P/E contracts must cover every SSD')
        if any(not isinstance(context.live_pages_by_segment.get(s), (int, np.integer))
               or context.live_pages_by_segment[s] < 0 for s in ids):
            raise ValueError('component live statistics are incomplete or invalid')
        self.deployment = deploy_component_roles(
            state=state, catalog=catalog, segment_ids=ids, profiles=decision.profiles,
            live_pages_by_segment=context.live_pages_by_segment, previous=self.deployment)
        initial = self.prepare_snapshot(
            snapshot_id=decision.snapshot_id,
            structure_fingerprint=self.deployment.structure_fingerprint,
        )
        self._prepared_initial = initial
        role_index = {role.role_id: i for i, role in enumerate(catalog.roles)}
        columns = np.asarray([role_index.get(self.deployment.role_by_ssd[d], -1) for d in ssds])
        masks = tuple(np.isin(np.arange(decision.profiles.shape[1]), role.component_indices) for role in catalog.roles)
        coverage = np.column_stack([decision.profiles[:, mask].sum(axis=1) for mask in masks]) if masks else np.zeros((len(ids), 0))
        live = np.asarray([context.live_pages_by_segment[s] for s in ids], dtype=np.int64)
        available = decision.available & np.isclose(decision.profiles.sum(axis=1), 1., atol=1e-6, rtol=0)
        movable = available & (live > 0)
        if not initial:
            movable &= decision.certified
        movable &= np.asarray([s not in self._committed for s in ids], dtype=bool)
        problem = AffinityPlacementProblem(
            segment_ids=ids, volume_ids=decision.volume_ids, ssd_ids=ssds,
            origin=np.asarray([indexes[state.assignments[s]] for s in ids]),
            host=decision.host_write_pages, live=live, profiles=decision.profiles,
            coverage=coverage, role_masks=masks, role_columns=columns, movable=movable,
            certified=decision.certified,
            planned=np.asarray([context.capacity_limits_by_ssd[d].planned_pages for d in ssds]),
            execution=np.asarray([context.capacity_limits_by_ssd[d].execution_pages for d in ssds]),
            minimum_compatibility=catalog.config.minimum_compatibility,
            core_floor=catalog.config.minimum_core_quality,
            pool_write_tolerance=catalog.config.write_tolerance,
            pool_live_tolerance=catalog.config.live_tolerance, config=self.config,
            neutral_affinity=self.neutral_affinity)
        return problem

    def plan(self, context: MigrationContext):
        problem = self._problem_from_context(context)
        initial = self._prepared_initial
        shared_mass = context.component_decision.shared_mass
        return self.plan_prepared(
            context,
            problem=problem,
            initial=initial,
            policy='weave',
            role_backend='component_roles',
            catalog_snapshot_id=context.role_catalog.snapshot_id,
            deployment={str(k): v for k, v in self.deployment.role_by_ssd.items()},
            shared_mass=shared_mass,
        )

    def plan_prepared(
        self,
        context: MigrationContext,
        *,
        problem: AffinityPlacementProblem,
        initial: bool,
        policy: str,
        role_backend: str,
        catalog_snapshot_id: str,
        deployment: dict[str, object],
        shared_mass: np.ndarray,
        extra_diagnostics: dict | None = None,
    ):
        """Solve and stage one adapter-built affinity problem.

        The adapter defines role affinities. Both role backends use reference
        construction, minimum-copy planning, independent whole-Segment
        validation and capacity-safe execution batches.
        """
        started = perf_counter()
        if self._active_structure is None or self._snapshot_id is None:
            raise ValueError('prepare_snapshot must precede prepared affinity planning')
        shared_mass = np.asarray(shared_mass, dtype=float)
        if shared_mass.shape != (len(problem.segment_ids),):
            raise ValueError('prepared affinity shared mass has the wrong population')
        self._problem = problem
        before = problem.summary(problem.metrics(problem.origin))
        common = {
            'migration_algorithm': (
                'role_total_affinity_minimum_copy_v1'
            ),
            'role_backend': role_backend, 'role_backend_initialized': True,
            'catalog_snapshot_id': catalog_snapshot_id,
            'decision_snapshot_id': self._snapshot_id,
            'deployment': deployment,
            'phase': 'initial_formation' if initial else 'certified_maintenance',
            'candidate_population': 'available' if initial else 'certified',
            'candidate_segments': int(problem.movable.sum()),
            'candidate_host_share': float(problem.host[problem.movable].sum()/max(problem.host.sum(), 1)),
            'certified_segments': int(problem.certified.sum()),
            'catalog_locked_segments': len(self._committed), 'before': before,
            'copy_peak_fraction': self.config.copy_peak_fraction,
            'affinity_retention': self.config.affinity_retention,
            'selection_mode': 'minimum_copy',
            'score_constraint_mode': 'reference_total_affinity',
            'single_touch_scope': self._snapshot_id,
            **(extra_diagnostics or {}),
        }

        def no_action(status, diagnostics=None):
            return MigrationPlan(policy=policy, moves=(), execution_batches=(), diagnostics={
                **common, **(diagnostics or {}), 'status': status, 'stop_reason': status,
                'after': before, 'planner_seconds': perf_counter()-started})

        if not context.migration_allowed: return no_action('migration_paused')
        if not problem.role_count: return no_action('no_specialized_roles')
        if problem.host.sum() <= 0: return no_action('no_current_host_writes')
        if self._completed_snapshot == self._snapshot_id and not initial:
            return no_action('decision_already_committed')
        target, batches, diagnostics, reference = plan_affinity(
            problem,
            progress_callback=self._report,
        )
        if reference is None:
            return no_action(diagnostics['stop'], diagnostics)
        valid, facts, reasons = problem.validate(target, ())
        self._required_score = diagnostics['required_score_pages']
        if not valid or score(problem, target) + 1e-6 * max(problem.host.mean(), 1) < self._required_score:
            raise RuntimeError('component plan failed independent terminal validation: ' + ','.join(reasons))
        path = validate_copy_waves(batches=batches, origin=problem.origin, target=target,
            live=problem.live, planned=problem.planned, execution=problem.execution,
            copy_peak_fraction=self.config.copy_peak_fraction)
        if not path['complete']:
            raise RuntimeError('component plan has an incomplete copy path')
        moves = []
        for wave_index, batch in enumerate(batches):
            wave_ids = tuple(problem.segment_ids[row] for row in batch)
            self._pending_waves.append(wave_ids)
            for row in batch:
                sid = problem.segment_ids[row];destination = problem.ssd_ids[int(target[row])]
                self._pending_destinations[sid] = destination
                moves.append(MigrationMove(segment_id=sid,
                    source_ssd_id=problem.ssd_ids[int(problem.origin[row])], target_ssd_id=destination,
                    estimated_live_pages=int(problem.live[row]), reason='role_affinity',
                    diagnostics={'decision_snapshot_id': self._snapshot_id,
                        'atomic_unit_id': f'component-wave-{wave_index}',
                        'certified': bool(problem.certified[row]),
                        'shared_mass': float(shared_mass[row])}))
        if not moves:
            self._completed_structure = self._active_structure
            self._completed_snapshot = self._snapshot_id
        changed = target != problem.origin
        return MigrationPlan(policy=policy, moves=tuple(moves), execution_batches=tuple(self._pending_waves),
            diagnostics={**common, **diagnostics, 'status': 'planned_total_affinity_migrations' if moves else 'verified_resident_layout',
                'stop_reason': diagnostics['stop'], 'after': problem.summary(facts),
                'path_verification': path, 'copy_pages': int(problem.live[changed].sum()),
                'uncertified_copy_pages': int(problem.live[changed & ~problem.certified].sum()),
                'reference_copy_pages': int(problem.live[reference != problem.origin].sum()),
                'planner_seconds': perf_counter()-started})


__all__ = ['ComponentMigrationConfig', 'ComponentMigrationPlanner']

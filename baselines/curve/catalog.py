"""baselines.curve.catalog: paper comparison implementation."""
from __future__ import annotations
from baselines.curve.model import AffinityPlan
from baselines.curve.model import EvidenceState
from baselines.curve.model import HomePoolState
from weave.features.lifecycle import LifecycleFeature
from baselines.curve.model import PlacementClassKind
from baselines.curve.model import PlacementClassState
from baselines.curve.model import ProfileGroupDisposition
from baselines.curve.model import ProfileGroupState
from weave.features.retention import RetentionBinding
from baselines.curve.model import CurveSegmentState
from baselines.curve.model import VolumeProfileGroup
from dataclasses import dataclass
from collections import defaultdict
from dataclasses import field
import hashlib
import json
from weave.features.lifecycle import lifecycle_distance
import numpy as np


@dataclass
class CurveReferenceState:
    profile_groups: dict
    classes: dict
    representation_id: str
    component_labels: tuple[str, ...]
    training_window: tuple[int, int]
    metadata: dict
    segments: dict = field(default_factory=dict)
    last_window: tuple[int, int] | None = None
    qualified_tentative: frozenset[str] = frozenset()

    @property
    def home_class_by_ssd(self):
        return {d: key for key, c in self.classes.items() for d in c.home_ssd_ids}

    @property
    def home_pool_by_ssd(self):
        return {d: p.home_pool_id for c in self.classes.values() for p in c.home_pools for d in p.ssd_ids}

    @property
    def structure_fingerprint(self):
        payload = {"representation": self.representation_id, "labels": self.component_labels,
                   "training_window": self.training_window,
                   "groups": {g: v.to_dict() for g, v in self.profile_groups.items()},
                   "classes": {g: v.to_dict() for g, v in self.classes.items()}}
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

    @classmethod
    def from_pools(cls, snapshot, metadata):
        groups, classes = {}, {}
        total_h = sum(v['host_write_pages'] for v in metadata['class_resources'].values())
        total_v = sum(v['live_pages'] for v in metadata['class_resources'].values())
        for cid, members in metadata['group_ids_by_class'].items():
            resources = metadata['class_resources'][cid]
            classes[cid] = PlacementClassState(cid,
                PlacementClassKind.TAIL if cid == 'shared-tail' else PlacementClassKind.ORDINARY,
                (HomePoolState(cid + '/H000', cid, tuple(metadata['homes'][cid])),), tuple(members),
                None if len(members) != 1 else LifecycleFeature(tuple(metadata['profile_groups'][members[0]]['prototype'])),
                resources['host_write_pages'], resources['live_pages'], resources['segments'])
        for gid, detail in metadata['profile_groups'].items():
            proto = LifecycleFeature(tuple(detail['prototype']))
            ordered = sorted(classes, key=lambda cid: (min(lifecycle_distance(proto,
                LifecycleFeature(tuple(metadata['profile_groups'][other]['prototype'])))
                for other in classes[cid].profile_group_ids), cid))
            groups[gid] = ProfileGroupState(gid, proto, detail['class_id'], detail['segments'],
                detail['host_write_pages'], detail['live_pages'], detail['host_write_pages']/max(1,total_h),
                detail['live_pages']/max(1,total_v),
                ProfileGroupDisposition.SHARED_TAIL if detail['class_id']=='shared-tail' else ProfileGroupDisposition.MAJOR,
                tuple(ordered))
        return cls(groups, classes, snapshot.representation_id, snapshot.component_labels,
                   snapshot.profile_window_slots, metadata)

    def observe(self, snapshot, *, required=2):
        if (snapshot.representation_id != self.representation_id
                or snapshot.component_labels != self.component_labels):
            raise ValueError('frozen curve representation changed')
        start, end = snapshot.profile_window_slots
        width = self.training_window[1]-self.training_window[0]
        if end-start != width or start % width or end % width:
            raise ValueError('curve binding requires aligned independent profile windows')
        if self.last_window is not None and end < self.last_window[1]:
            raise ValueError('curve binding cannot move backward in time')
        if self.last_window == snapshot.profile_window_slots:
            return
        gids = tuple(sorted(self.profile_groups))
        distances = np.column_stack([np.sqrt(np.mean((snapshot.profiles-np.array(
            self.profile_groups[g].prototype.values))**2, axis=1)) for g in gids])
        nearest = np.argmin(distances, axis=1)
        ambiguous = (np.partition(distances, 1, axis=1)[:, 0] == np.partition(distances, 1, axis=1)[:, 1]
                     if len(gids)>1 else np.zeros(len(nearest), dtype=bool))
        training = snapshot.profile_window_slots == self.training_window
        updated, tentative = {}, set()
        for i, sid in enumerate(snapshot.segment_ids):
            old = self.segments.get(sid)
            previous = old.retention_binding if old is not None else RetentionBinding()
            reason = 'no_evidence' if not snapshot.available[i] else 'ambiguous' if ambiguous[i] else 'eligible'
            group = gids[int(nearest[i])] if reason=='eligible' else None
            binding = previous.advance(batch=end//width, group=group, reason=reason,
                                       required=required, training=training and reason=='eligible')
            updated[sid] = CurveSegmentState(sid, EvidenceState(binding.state.upper()),
                tentative_profile_group_id=binding.candidate if binding.state!='Bound' else None,
                bound_profile_group_id=binding.group, stable_assignment_windows=binding.streak,
                retention_binding=binding)
            if (binding.state=='Tentative' and binding.last_batch==end//width
                    and binding.reason in {'awaiting_consecutive','group_changed'}
                    and reason=='eligible' and not training):
                tentative.add(sid)
        self.segments, self.qualified_tentative = updated, frozenset(tentative)
        self.last_window = snapshot.profile_window_slots

    @property
    def actionable_bound(self):
        return frozenset(sid for sid, s in self.segments.items()
                         if s.retention_binding.usable and s.evidence_state==EvidenceState.BOUND)

    def affinity(self, snapshot):
        population = defaultdict(list)
        tentative = self.qualified_tentative
        row = {sid: i for i, sid in enumerate(snapshot.segment_ids)}
        bound = self.actionable_bound
        # Immovable but identified class members still count toward q and
        # actual spread; this never grants them migration permission.
        for sid in self.segments:
            binding = self.segments[sid].retention_binding
            gid = binding.group if binding.state=='Bound' else binding.candidate
            if gid is None:
                continue
            population[(snapshot.volume_ids[row[sid]],
                        self.profile_groups[gid].placement_class_id)].append(sid)
        groups, domains, pools = [], {}, {}
        for (volume, cid), members in sorted(population.items()):
            disks = self.classes[cid].home_ssd_ids
            width = min(len(members), len(disks))
            group = VolumeProfileGroup(volume, min(self.classes[cid].profile_group_ids), cid,
                tuple(sorted(members)), 0., 0., 0., 0., width, width,
                (len(members)+len(disks)-1)//len(disks), False,
                tuple(sorted(set(members)-bound)))
            groups.append(group)
            domains[group.group_id] = disks
            pools[group.group_id] = (self.classes[cid].home_pools[0].home_pool_id,)
        # No burst/elastic-count admission budget: actual resource bands and
        # per-class Volume spread are enforced by the direct-move ledger.
        limits = {p.home_pool_id: len(snapshot.segment_ids) for c in self.classes.values() for p in c.home_pools}
        return AffinityPlan(tuple(groups), domains, pools, limits, dict.fromkeys(limits, 0), 0)

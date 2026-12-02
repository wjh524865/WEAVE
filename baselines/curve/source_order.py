"""baselines.curve.source_order: paper comparison implementation."""
from __future__ import annotations
from collections import defaultdict


class DirectionalSourceOrder:
    """Re-rank devices, not all Segments, after each accepted move.

    Views share a checked set. Switching pressure cannot inspect a failed
    candidate twice in one pass, and newly arriving Segments never enter it.
    """

    def __init__(self, candidates, *, tracker, scorer, live, tentative=False):
        self.tracker = tracker
        self.scorer = scorer
        self.live = live
        self.tentative = tentative
        self.members = defaultdict(list)
        self.views = {}
        self.positions = defaultdict(int)
        self.checked = set()
        self.opportunity_keys = {}
        constraints = tracker.constraints
        for sid in sorted(candidates):
            source = tracker.assignment[sid]
            key = scorer.best_source_key(
                sid, source_ssd=source, target_ssds=constraints.allowed_ssds(sid),
                live_pages=live[sid],
            )
            self.opportunity_keys[sid] = key
            affinity = source not in constraints.allowed_ssds(sid) and key[0] < 0
            tier = 0 if tentative or affinity else 1
            self.members[(tier, source)].append(sid)

    def _view(self, tier, ssd, direction):
        index = (tier, ssd, direction)
        if index not in self.views:
            need = self.tracker.required_relief(ssd, direction) if direction != "gc" else 0
            writes = self.tracker.constraints.historical_write.segment_totals
            if direction == "capacity":
                key = lambda sid: (-min(self.live[sid], need), self.live[sid], sid)
            elif direction == "write":
                key = lambda sid: (-min(writes[sid], need), writes[sid], self.live[sid], sid)
            else:
                key = lambda sid: self.opportunity_keys[sid] if tier == 0 else (self.live[sid], sid)
            self.views[index] = sorted(self.members[(tier, ssd)], key=key)
        view = self.views[index]
        position = self.positions[index]
        while position < len(view) and view[position] in self.checked:
            position += 1
        self.positions[index] = position
        return view, position

    def pop(self):
        for tier in (0, 1):
            devices = sorted(
                (ssd for candidate_tier, ssd in self.members if candidate_tier == tier),
                key=self.tracker.source_priority, reverse=True,
            )
            for ssd in devices:
                direction = self.tracker.primary_direction(ssd)
                if direction is None and self.tentative:
                    continue
                direction = direction or "gc"
                view, position = self._view(tier, ssd, direction)
                while position < len(view):
                    sid = view[position]
                    self.positions[(tier, ssd, direction)] = position + 1
                    position += 1
                    if sid in self.checked:
                        continue
                    if not self.tracker.is_active(sid, phase=direction):
                        # A quiet device may later receive work. Its unused
                        # capacity/write views must remain available then.
                        continue
                    self.checked.add(sid)
                    return sid, direction, tier
        return None

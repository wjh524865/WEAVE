"""Significant-component atoms and deterministic role-anchor discovery."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from weave.roles.model import BehaviorAtom, RoleCandidate, RoleGenerationConfig, RoleGenerationRequest


def component_indices(mask: int, dimensions: int) -> tuple[int, ...]:
    return tuple(index for index in range(dimensions) if mask & (1 << index))


def build_behavior_atoms(
    request: RoleGenerationRequest,
    config: RoleGenerationConfig,
) -> tuple[BehaviorAtom, ...]:
    """Aggregate exact significant-component signatures plus one resource tail."""
    profiles = request.profiles
    host = request.host_write_pages
    live = request.live_pages
    known = request.known_profile
    naming = request.mature & known & (host > 0)
    bits = np.left_shift(
        np.uint32(1), np.arange(profiles.shape[1], dtype=np.uint32)
    )
    masks = ((profiles > config.significant_mass) * bits).sum(
        axis=1, dtype=np.uint32
    )
    total_host = int(host.sum(dtype=np.int64))
    total_live = int(live.sum(dtype=np.int64))
    atoms: list[BehaviorAtom] = []
    for raw_mask in sorted(set(int(value) for value in masks[naming].tolist())):
        selected = naming & (masks == raw_mask)
        host_pages = int(host[selected].sum(dtype=np.int64))
        live_pages = int(live[selected].sum(dtype=np.int64))
        curve = (
            (profiles[selected] * host[selected, None]).sum(axis=0) / host_pages
        )
        width = len(component_indices(raw_mask, profiles.shape[1]))
        atoms.append(
            BehaviorAtom(
                atom_id=f"component-mask-{raw_mask:0x}",
                signature_mask=raw_mask,
                component_indices=component_indices(raw_mask, profiles.shape[1]),
                member_count=int(selected.sum()),
                host_write_pages=host_pages,
                live_pages=live_pages,
                host_write_share=host_pages / total_host,
                live_share=live_pages / total_live,
                curve=tuple(float(value) for value in curve),
                category=(
                    "narrow"
                    if width <= config.max_dictionary_components
                    else "broad"
                ),
            )
        )
    residual = ~naming
    residual_host = int(host[residual].sum(dtype=np.int64))
    residual_live = int(live[residual].sum(dtype=np.int64))
    atoms.append(
        BehaviorAtom(
            atom_id="resource-background",
            signature_mask=None,
            component_indices=(),
            member_count=int(residual.sum()),
            host_write_pages=residual_host,
            live_pages=residual_live,
            host_write_share=residual_host / total_host,
            live_share=residual_live / total_live,
            curve=tuple(0.0 for _ in request.component_labels),
            category="resource_background",
        )
    )
    return tuple(atoms)


def discover_role_candidates(
    atoms: tuple[BehaviorAtom, ...],
    request: RoleGenerationRequest,
    config: RoleGenerationConfig,
) -> tuple[tuple[BehaviorAtom, ...], tuple[RoleCandidate, ...], tuple[dict, ...]]:
    """Screen one-device anchors and remove only mutually covered names."""
    raw: list[int] = []
    for atom_index, atom in enumerate(atoms):
        if atom.signature_mask is None:
            continue
        if len(atom.component_indices) > config.max_dictionary_components:
            continue
        demand = request.device_count * max(
            atom.host_write_share, atom.live_share
        )
        if demand + 1e-12 >= config.minimum_candidate_device_demand:
            raw.append(atom_index)
    raw.sort(
        key=lambda index: (
            -max(atoms[index].host_write_share, atoms[index].live_share),
            int(atoms[index].signature_mask),
        )
    )
    kept: list[int] = []
    removed: list[dict] = []
    for atom_index in raw:
        atom = atoms[atom_index]
        curve = np.asarray(atom.curve)
        redundant_with = None
        for kept_index in kept:
            anchor = atoms[kept_index]
            reverse = np.asarray(anchor.curve)
            in_anchor = float(curve[list(anchor.component_indices)].sum())
            in_atom = float(reverse[list(atom.component_indices)].sum())
            if (
                in_anchor + 1e-12 >= config.redundancy_coverage
                and in_atom + 1e-12 >= config.redundancy_coverage
            ):
                redundant_with = kept_index
                break
        if redundant_with is None:
            kept.append(atom_index)
        else:
            removed.append(
                {
                    "signature_mask": atom.signature_mask,
                    "redundant_with_mask": atoms[redundant_with].signature_mask,
                }
            )
    kept_masks = {atoms[index].signature_mask for index in kept}
    removed_masks = {item["signature_mask"] for item in removed}
    classified = []
    for atom in atoms:
        if atom.signature_mask in kept_masks:
            category = "anchor"
        elif atom.signature_mask in removed_masks:
            category = "redundant"
        else:
            category = atom.category
        classified.append(replace(atom, category=category))
    candidates = tuple(
        RoleCandidate(
            candidate_index=index,
            signature_mask=int(classified[atom_index].signature_mask),
            component_indices=classified[atom_index].component_indices,
            seed_atom_index=atom_index,
            native_host_write_share=classified[atom_index].host_write_share,
            native_live_share=classified[atom_index].live_share,
            seed_curve=classified[atom_index].curve,
        )
        for index, atom_index in enumerate(kept)
    )
    return tuple(classified), candidates, tuple(removed)


def affinity_matrix(
    atoms: tuple[BehaviorAtom, ...],
    candidates: tuple[RoleCandidate, ...],
) -> np.ndarray:
    affinity = np.zeros((len(atoms), len(candidates)), dtype=np.float64)
    for atom_index, atom in enumerate(atoms):
        curve = np.asarray(atom.curve)
        for role_index, role in enumerate(candidates):
            affinity[atom_index, role_index] = curve[
                list(role.component_indices)
            ].sum()
    return affinity


__all__ = [
    "affinity_matrix",
    "build_behavior_atoms",
    "component_indices",
    "discover_role_candidates",
]

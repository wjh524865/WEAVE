#include "Simulator.hpp"
#include "AdaptiveMechanismDiagnostics.hpp"
#include "GCMechanismDiagnostics.hpp"
#include "GCExposureDiagnostics.hpp"
#include "RULifecycleDiagnostics.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace wasp {

namespace {

uint64_t elapsed_nanoseconds(
    const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
}

wasp_ssd_victim_view victim_view(const SegmentMeta& segment,
                                 uint32_t id, uint32_t segment_size) {
    wasp_ssd_victim_view view;
    view.id = id;
    view.blocks = segment_size;
    view.invalid_blocks = segment.invalid_blocks;
    view.seal_timestamp = segment.seal_timestamp;
    return view;
}

}  // namespace

bool Simulator::adaptive_victim_precedes(
    ssd_policy::VictimRule rule,
    uint32_t candidate_id,
    uint32_t incumbent_id,
    uint64_t policy_clock) const {
    const SegmentMeta& candidate = segments_[candidate_id];
    const SegmentMeta& incumbent = segments_[incumbent_id];
    const uint64_t candidate_seal = adaptive_unit_stamp_[candidate_id];
    const uint64_t incumbent_seal = adaptive_unit_stamp_[incumbent_id];
    if (candidate_seal > policy_clock || incumbent_seal > policy_clock) {
        throw std::logic_error(
            "adaptive victim age clock precedes a sealed Segment stamp");
    }
    const bool older = candidate_seal < incumbent_seal ||
        (candidate_seal == incumbent_seal && candidate_id < incumbent_id);
    switch (rule) {
    case ssd_policy::VictimRule::OldestSealed:
        return older;
    case ssd_policy::VictimRule::FewestValid:
        return candidate.valid_blocks < incumbent.valid_blocks ||
            (candidate.valid_blocks == incumbent.valid_blocks && older);
    case ssd_policy::VictimRule::CostBenefit: {
        // CB_VS(): an all-invalid unit wins at once; otherwise
        // invalid * sqrt(age) / live with age on the policy's write clock.
        if (candidate.valid_blocks == 0 || incumbent.valid_blocks == 0) {
            return incumbent.valid_blocks != 0 || (candidate.valid_blocks == 0 && older);
        }
        const double candidate_score = static_cast<double>(candidate.invalid_blocks) *
            std::sqrt(static_cast<double>(policy_clock - candidate_seal)) /
            static_cast<double>(candidate.valid_blocks);
        const double incumbent_score = static_cast<double>(incumbent.invalid_blocks) *
            std::sqrt(static_cast<double>(policy_clock - incumbent_seal)) /
            static_cast<double>(incumbent.valid_blocks);
        if (candidate_score != incumbent_score) {
            return candidate_score > incumbent_score;
        }
        // equal-score order is unspecified. Prefer actual garbage on a tie so
        // the deterministic port does not turn a zero-age CB tie into an
        // arbitrary all-live recopy loop. Non-ties and BIR queue priority are

        return older;
    }
    case ssd_policy::VictimRule::CostBenefitLinear: {
        if (candidate.valid_blocks == 0 || incumbent.valid_blocks == 0) {
            return incumbent.valid_blocks != 0 ||
                (candidate.valid_blocks == 0 && older);
        }
        const long double candidate_score =
            static_cast<long double>(candidate.invalid_blocks) *
            static_cast<long double>(policy_clock - candidate_seal) /
            static_cast<long double>(candidate.valid_blocks);
        const long double incumbent_score =
            static_cast<long double>(incumbent.invalid_blocks) *
            static_cast<long double>(policy_clock - incumbent_seal) /
            static_cast<long double>(incumbent.valid_blocks);
        return candidate_score > incumbent_score ||
            (candidate_score == incumbent_score && older);
    }
    }
    throw std::logic_error("unknown adaptive victim rule");
}

uint64_t Simulator::allocatable_blocks() const {
    uint64_t result =
        static_cast<uint64_t>(free_segment_ids_.size()) *
        static_cast<uint64_t>(config_.segment_size);
    for (size_t slot = 0; slot < open_segment_ids_.size(); ++slot) {
        const uint32_t segment_id = open_segment_ids_[slot];
        if (segment_id != INVALID_SEGMENT) {
            result += static_cast<uint64_t>(
                config_.segment_size -
                segments_[segment_id].used_blocks);
        }
    }
    return result;
}

bool Simulator::gc_required() const {
    return free_segment_ids_.size() < policy_gc_target_segments_;
}

uint32_t Simulator::select_victim() {
    const std::chrono::steady_clock::time_point selection_started =
        std::chrono::steady_clock::now();
    const size_t candidate_count = adaptive_policy()
        ? sealed_segment_ids_.size()
        : dirty_segment_ids_.size();
    uint32_t best = INVALID_SEGMENT;

    if (adaptive_policy()) {
        if (sealed_segment_ids_.empty()) {
            return INVALID_SEGMENT;
        }
        ssd_policy::GroupRuntimeView groups;
        groups.unit_clock = minos_policy_
            ? user_writes_
            : adaptive_policy()->ingress_clock();
        groups.total_usable_segments = static_cast<uint64_t>(segment_count_);
        const std::vector<uint32_t>& sealed_counts = group_manager_.sealed_counts();
        groups.sealed_segments.assign(sealed_counts.begin(), sealed_counts.end());
        groups.oldest_unit_stamp.assign(
            groups.sealed_segments.size(), std::numeric_limits<uint64_t>::max());
        for (size_t index = 0; index < sealed_segment_ids_.size(); ++index) {
            const uint32_t segment_id = sealed_segment_ids_[index];
            const SegmentMeta& segment = segments_[segment_id];
            if (segment.class_id == 0 || segment.class_id > groups.sealed_segments.size()) {
                throw std::logic_error("adaptive victim candidate has invalid group class");
            }
            const uint32_t group = segment.class_id - 1;
            groups.oldest_unit_stamp[group] = std::min(
                groups.oldest_unit_stamp[group],
                adaptive_unit_stamp_[segment_id]);
        }
        const ssd_policy::VictimSelection selection =
            adaptive_policy()->choose_victim(groups);
        if (selection.first_group == ssd_policy::INVALID_ADAPTIVE_GROUP) {
            return INVALID_SEGMENT;
        }
        if (selection.first_group > selection.last_group ||
            selection.last_group >= groups.sealed_segments.size()) {
            throw std::logic_error("adaptive policy selected an invalid victim group range");
        }
        const uint64_t policy_clock = groups.unit_clock;
        size_t scans = 0;
        for (size_t index = 0; index < sealed_segment_ids_.size(); ++index) {
            const uint32_t segment_id = sealed_segment_ids_[index];
            const SegmentMeta& segment = segments_[segment_id];
            const uint32_t candidate_group = segment.class_id - 1u;
            if (candidate_group < selection.first_group || candidate_group > selection.last_group) {
                continue;
            }
            // A unit with no invalid pages cannot reclaim space under Cost-Benefit.
            if (selection.rule == ssd_policy::VictimRule::CostBenefitLinear && segment.invalid_blocks == 0) {
                continue;
            }
            ++scans;
            if (best == INVALID_SEGMENT || adaptive_victim_precedes(selection.rule, segment_id, best, policy_clock)) {
                best = segment_id;
            }
        }
        timing_.gc_victim_selection_inclusive_ns +=
            elapsed_nanoseconds(selection_started);
        ++timing_.gc_victim_selection_calls;
        timing_.gc_candidate_scans += scans;
        return best;
    }
    for (size_t index = 0; index < dirty_segment_ids_.size(); ++index) {
        const uint32_t segment_id = dirty_segment_ids_[index];
        if (best == INVALID_SEGMENT) {
            best = segment_id;
            continue;
        }
        const wasp_ssd_victim_view candidate = victim_view(
            segments_[segment_id], segment_id, config_.segment_size);
        const wasp_ssd_victim_view incumbent = victim_view(
            segments_[best], best, config_.segment_size);
        const int order = wasp_ssd_victim_precedes(
            static_cast<wasp_ssd_gc>(config_.gc), &candidate, &incumbent,
            logical_timestamp_);
        if (order < 0) {
            throw std::logic_error("invalid victim policy view");
        }
        if (order > 0) {
            best = segment_id;
        }
    }
    timing_.gc_victim_selection_inclusive_ns +=
        elapsed_nanoseconds(selection_started);
    ++timing_.gc_victim_selection_calls;
    timing_.gc_candidate_scans += candidate_count;
    return best;
}

void Simulator::record_sepbit_class1_gc(const SegmentMeta& victim) {
    if (config_.placement != PlacementKind::SEPBIT ||
        victim.class_id != 1 ||
        victim.creation_timestamp ==
            std::numeric_limits<uint64_t>::max()) {
        return;
    }
    wasp_ssd_sepbit_state state;
    wasp_ssd_sepbit_init(&state);
    state.sample_count = static_cast<uint32_t>(class1_lifespans_.size());
    state.average_lifespan = avg_segment_lifespan_;
    std::copy(class1_lifespans_.begin(), class1_lifespans_.end(),
              state.class1_lifespans);
    const wasp_ssd_reclaim_observation observation = {
        victim.creation_timestamp,
        victim.class_id,
    };
    if (wasp_ssd_sepbit_observe_reclaim(
            &state, &observation, logical_timestamp_) < 0) {
        throw std::logic_error("invalid SepBIT observation state");
    }
    class1_lifespans_.assign(state.class1_lifespans,
                            state.class1_lifespans + state.sample_count);
    avg_segment_lifespan_ = state.average_lifespan;
}

void Simulator::remove_sealed_segment(uint32_t segment_id) {
    SegmentMeta& segment = segments_[segment_id];
    if (segment.state != SegmentState::SEALED ||
        segment.sealed_position >= sealed_segment_ids_.size() ||
        sealed_segment_ids_[segment.sealed_position] != segment_id) {
        throw std::logic_error("Corrupt sealed-vector position");
    }
    const uint32_t position = segment.sealed_position;
    const uint32_t moved = sealed_segment_ids_.back();
    sealed_segment_ids_[position] = moved;
    segments_[moved].sealed_position = position;
    sealed_segment_ids_.pop_back();
    segment.sealed_position = INVALID_SEGMENT;
}

void Simulator::mark_segment_dirty(uint32_t segment_id) {
    SegmentMeta& segment = segments_[segment_id];
    if (segment.state != SegmentState::SEALED || segment.invalid_blocks == 0) {
        throw std::logic_error(
            "Only sealed segments containing invalid pages may enter the dirty index");
    }
    if (segment.dirty_position != INVALID_SEGMENT) {
        return;
    }
    segment.dirty_position =
        static_cast<uint32_t>(dirty_segment_ids_.size());
    dirty_segment_ids_.push_back(segment_id);
}

void Simulator::remove_dirty_segment(uint32_t segment_id) {
    SegmentMeta& segment = segments_[segment_id];
    if (segment.dirty_position >= dirty_segment_ids_.size() ||
        dirty_segment_ids_[segment.dirty_position] != segment_id) {
        throw std::logic_error("Corrupt dirty-vector position");
    }
    const uint32_t position = segment.dirty_position;
    const uint32_t moved = dirty_segment_ids_.back();
    dirty_segment_ids_[position] = moved;
    segments_[moved].dirty_position = position;
    dirty_segment_ids_.pop_back();
    segment.dirty_position = INVALID_SEGMENT;
}

void Simulator::release_victim(uint32_t victim_id) {
    SegmentMeta& victim = segments_[victim_id];

    group_manager_.on_release(victim.class_id);
    if (victim.dirty_position != INVALID_SEGMENT) {
        remove_dirty_segment(victim_id);
    }
    remove_sealed_segment(victim_id);
    const uint64_t base = segment_base(victim_id);
    std::fill(
        physical_slots_.begin() + static_cast<size_t>(base),
        physical_slots_.begin() +
            static_cast<size_t>(base + victim.used_blocks),
        INVALID_VBA);
    if (gc_mechanism_diagnostics_) {
        gc_mechanism_diagnostics_->reset_physical_segment(victim_id);
    }
    if (gc_exposure_diagnostics_) gc_exposure_diagnostics_->release_segment(victim_id);
    if (ru_diagnostics_) ru_diagnostics_->release(victim_id);
    victim = SegmentMeta();
    free_segment_ids_.push_back(victim_id);
}

void Simulator::perform_gc(uint32_t victim_id) {
    const std::chrono::steady_clock::time_point perform_started =
        std::chrono::steady_clock::now();
    SegmentMeta& victim = segments_[victim_id];
    if (victim.state != SegmentState::SEALED || (victim.invalid_blocks == 0 && !adaptive_policy())) {
        throw std::logic_error(
            "GC victims must contain invalid pages unless the stateful policy permits all-live age-chain collection");
    }
    const uint64_t expected_valid = victim.valid_blocks;
    if (ru_diagnostics_) ru_diagnostics_->snapshot("gc",victim_id,victim.class_id,
        victim.used_blocks,victim.valid_blocks,logical_timestamp_,user_writes_,avg_segment_lifespan_);
    const uint64_t base = segment_base(victim_id);
    if (gc_exposure_diagnostics_) {
        gc_exposure_diagnostics_->record_victim(
            victim_id, victim.class_id, victim.used_blocks, victim.valid_blocks,
            victim.seal_timestamp, logical_timestamp_);
    }
    if (gc_mechanism_diagnostics_) {
        if (victim.seal_timestamp == std::numeric_limits<uint64_t>::max() ||
            victim.seal_timestamp > logical_timestamp_) {
            throw std::logic_error("diagnostic victim has invalid seal timestamp");
        }
        gc_mechanism_diagnostics_->record_victim(
            victim_id,
            victim.class_id,
            victim.used_blocks,
            victim.valid_blocks,
            victim.invalid_blocks,
            logical_timestamp_ - victim.seal_timestamp,
            &physical_slots_[static_cast<size_t>(base)]);
    }
    uint64_t migrated = 0;
    const std::chrono::steady_clock::time_point migration_started =
        std::chrono::steady_clock::now();
    for (uint32_t offset = 0; offset < victim.used_blocks; ++offset) {
        const uint64_t old_pba = base + offset;
        const uint64_t vba =
            physical_slots_[static_cast<size_t>(old_pba)];
        if (vba == INVALID_VBA) {
            continue;
        }
        migrate_gc_block(vba, old_pba);
        ++migrated;
    }
    timing_.gc_migration_ns += elapsed_nanoseconds(migration_started);
    if (migrated != expected_valid) {
        throw std::logic_error("GC copy count differs from victim metadata");
    }

    // Update SepBIT's class-1 estimator only after every block has moved,
    // preserving migrate-then-record ordering at the 16-sample boundary.
    record_sepbit_class1_gc(victim);
    if (adaptive_policy()) {
        ssd_policy::VictimCandidateView observation;
        observation.segment_id = victim_id;
        observation.group = victim.class_id - 1;
        observation.unit_stamp = adaptive_unit_stamp_[victim_id];
        observation.valid_pages = expected_valid;
        observation.total_pages = victim.used_blocks;
        adaptive_policy()->observe_victim(
            observation, migrated, ssd_policy::ReclaimReason::SpacePressure);
        if (adaptive_mechanism_diagnostics_) {
            const uint64_t ingress = user_writes_;
            adaptive_mechanism_diagnostics_->record_victim(
                observation.group, expected_valid, victim.used_blocks,
                ingress >= observation.unit_stamp
                    ? ingress - observation.unit_stamp : 0);
        }
    }
    const std::chrono::steady_clock::time_point release_started =
        std::chrono::steady_clock::now();
    release_victim(victim_id);
    timing_.gc_release_ns += elapsed_nanoseconds(release_started);
    ++gc_count_;
    ++timing_.gc_victims_reclaimed;
    if (config_.check_invariants) {
        const std::chrono::steady_clock::time_point invariant_started =
            std::chrono::steady_clock::now();
        check_invariants(true);
        timing_.gc_invariant_ns += elapsed_nanoseconds(invariant_started);
    }
    timing_.gc_perform_ns += elapsed_nanoseconds(perform_started);
}

void Simulator::run_gc_batch(
    uint64_t host_reopen_reserve) {
    const std::chrono::steady_clock::time_point batch_started =
        std::chrono::steady_clock::now();
    ++timing_.gc_batch_calls;
    if (in_gc_) {
        throw std::logic_error("Recursive GC is not allowed");
    }

    in_gc_ = true;
    gc_deferred_ = false;

    try {
        while (gc_required()) {
            uint32_t victim = select_victim();
            if (victim == INVALID_SEGMENT) {
                // A finite trace may legitimately reach the threshold while
                // no current unit is eligible. A later policy-clock advance or
                // invalidation wakes this same single-threshold controller;
                // there is no recursive GC check in migration seals.
                gc_deferred_ = true;
                ++gc_threshold_unmet_count_;
                break;
            }
            const uint64_t before = allocatable_blocks();
            perform_gc(victim);

            const uint64_t after = allocatable_blocks();

            if (after <= before) {
                throw std::runtime_error("GC did not restore allocatable space");
            }

        }
    } catch (...) {
        in_gc_ = false;
        throw;
    }
    in_gc_ = false;
    if (free_segment_ids_.size() < host_reopen_reserve) {
        throw std::runtime_error(
            "GC did not reserve an open segment for the pending user write");
    }
    timing_.gc_batch_ns += elapsed_nanoseconds(batch_started);
}

}  // namespace wasp

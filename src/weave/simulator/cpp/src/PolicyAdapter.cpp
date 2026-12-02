#include "Simulator.hpp"
#include "AdaptiveMechanismDiagnostics.hpp"

#include <algorithm>
#include <stdexcept>

namespace wasp {

ssd_policy::AdaptiveGroupPolicy* Simulator::adaptive_policy() {
    return minos_policy_.get();
}

const ssd_policy::AdaptiveGroupPolicy* Simulator::adaptive_policy() const {
    return minos_policy_.get();
}

const std::vector<uint32_t>& Simulator::adaptive_sealed_units() const {
    // Indexed by group; entries past the active layout stay zero.
    return group_manager_.sealed_counts();
}

ssd_policy::AdaptivePlacement Simulator::place_adaptive_prefill(uint64_t vba) {
    ssd_policy::AdaptiveGroupPolicy* policy = adaptive_policy();
    if (policy == NULL) {
        throw std::logic_error("adaptive prefill adapter has no policy state");
    }
    ssd_policy::IngressPageView input;
    input.kind = ssd_policy::AdaptiveIngressKind::Prefill;
    input.vba = vba;
    input.ingress_clock = policy->ingress_clock();
    input.host_writes = user_writes_;
    input.unit_clock = user_writes_;
    return policy->place(input);
}

ssd_policy::AdaptivePlacement Simulator::place_adaptive_ingress(
    uint64_t vba,
    bool migration,
    const AdaptiveBlockInfo& info) {
    ssd_policy::AdaptiveGroupPolicy* policy = adaptive_policy();
    if (policy == NULL) {
        throw std::logic_error("adaptive ingress adapter has no policy state");
    }
    ssd_policy::IngressPageView input;
    input.kind = migration
        ? ssd_policy::AdaptiveIngressKind::Migration
        : ssd_policy::AdaptiveIngressKind::UserWrite;
    input.vba = vba;
    input.ingress_clock = policy->ingress_clock();
    input.host_writes = user_writes_ + (migration ? 0 : 1);
    input.gc_writes = gc_writes_;
    input.unit_clock = user_writes_;
    input.sealed_units = &adaptive_sealed_units();
    if (info.pba != INVALID_PBA) {
        const uint32_t previous_segment = static_cast<uint32_t>(
            info.pba / config_.segment_size);
        const SegmentMeta& previous = segments_[previous_segment];
        if (previous.class_id == 0) {
            throw std::logic_error("adaptive previous page belongs to no active group");
        }
        input.previous.present = true;
        input.previous.group = previous.class_id - 1;
        input.previous.unit_stamp =
            adaptive_unit_stamp_[previous_segment];
        input.previous.policy_state = info.policy_state;
    }
    const ssd_policy::AdaptivePlacement placement = policy->place(input);
    if (adaptive_mechanism_diagnostics_) {
        adaptive_mechanism_diagnostics_->record_ingress(
            placement.group, !migration);
    }
    return placement;
}

ssd_policy::AdaptivePlacement Simulator::relocate_adaptive_page(
    uint64_t vba,
    uint64_t old_pba,
    const AdaptiveBlockInfo& info) {
    ssd_policy::AdaptiveGroupPolicy* policy = adaptive_policy();
    if (policy == NULL || info.pba != old_pba) {
        throw std::logic_error("adaptive GC adapter lost exact page ownership");
    }
    const uint32_t source_segment = static_cast<uint32_t>(
        old_pba / config_.segment_size);
    const SegmentMeta& source = segments_[source_segment];
    if (source.class_id == 0) {
        throw std::logic_error("adaptive GC source belongs to no active group");
    }
    ssd_policy::GcPageView input;
    input.vba = vba;
    input.ingress_clock = policy->ingress_clock();
    input.source_group = source.class_id - 1;
    input.source_unit_stamp =
        adaptive_unit_stamp_[source_segment];
    input.unit_clock = user_writes_;
    input.policy_state = info.policy_state;
    input.sealed_units = &adaptive_sealed_units();
    const ssd_policy::AdaptivePlacement placement = policy->relocate(input);
    if (adaptive_mechanism_diagnostics_) {
        adaptive_mechanism_diagnostics_->record_relocation(
            input.source_group, placement.group, info.policy_state.gc_count);
    }
    return placement;
}

void Simulator::finish_adaptive_ingress() {
    if (minos_policy_) {
        update_peak_metadata_estimate();
    }
}

}  // namespace wasp

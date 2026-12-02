#include "Simulator.hpp"

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace wasp {

size_t Simulator::active_metadata_size() const {
    if (config_.placement == PlacementKind::SEPBIT) {
        return sepbit_metadata_.size();
    }
    if (config_.placement == PlacementKind::MINOS) {
        return adaptive_metadata_.size();
    }
    return  basic_metadata_.size();
}

size_t Simulator::active_metadata_capacity() const {
    if (config_.placement == PlacementKind::SEPBIT) {
        return sepbit_metadata_.capacity();
    }
    if (config_.placement == PlacementKind::MINOS) {
        return adaptive_metadata_.capacity();
    }
    return  basic_metadata_.capacity();
}

size_t Simulator::metadata_reserve_entries(uint64_t observed_entries) const {
    uint64_t target = std::max<uint64_t>(
        observed_entries, config_.vba_estimate);
    // Fixed-policy online runs do not necessarily have a frozen VBA estimate.
    // Their geometry already supplies a strict live-page upper bound, so build
    // the final table once instead of crossing a production-scale rehash.
    // Adaptive policies retain their explicitly frozen estimate because their
    // wider per-page state makes geometry-wide speculative allocation costly.
    if (!adaptive_policy() && config_.vba_estimate == 0) {
        target = std::max<uint64_t>(target, max_admissible_wss_blocks_);
    }
    if (target > std::numeric_limits<size_t>::max()) {
        throw std::length_error("metadata reserve exceeds size_t range");
    }
    return static_cast<size_t>(target);
}

uint64_t Simulator::active_metadata_bytes() const {
    if (config_.placement == PlacementKind::SEPBIT) {
        return sepbit_metadata_.estimated_bytes();
    }
    if (config_.placement == PlacementKind::MINOS) {
        return adaptive_metadata_.estimated_bytes();
    }
    return  basic_metadata_.estimated_bytes();
}

uint64_t Simulator::current_metadata_estimate() const {
    uint64_t bytes = 0;
    const bool deterministic_adaptive_estimate = adaptive_policy() != NULL;
    bytes += static_cast<uint64_t>(deterministic_adaptive_estimate
            ? segments_.size() : segments_.capacity()) *
             sizeof(SegmentMeta);
    bytes += static_cast<uint64_t>(deterministic_adaptive_estimate
            ? physical_slots_.size() : physical_slots_.capacity()) *
             sizeof(uint64_t);
    bytes += static_cast<uint64_t>(deterministic_adaptive_estimate
            ? free_segment_ids_.size() : free_segment_ids_.capacity()) *
             sizeof(uint32_t);
    bytes += static_cast<uint64_t>(deterministic_adaptive_estimate
            ? sealed_segment_ids_.size() : sealed_segment_ids_.capacity()) *
             sizeof(uint32_t);
    bytes += static_cast<uint64_t>(deterministic_adaptive_estimate
            ? dirty_segment_ids_.size() : dirty_segment_ids_.capacity()) *
             sizeof(uint32_t);
    bytes += static_cast<uint64_t>(deterministic_adaptive_estimate
            ? open_segment_ids_.size() : open_segment_ids_.capacity()) *
             sizeof(uint32_t);
    bytes += static_cast<uint64_t>(adaptive_unit_stamp_.size()) *
             sizeof(uint64_t);
    bytes += active_metadata_bytes();
    if (minos_policy_) {
        bytes += minos_policy_->estimated_state_bytes();
    }
    return bytes;
}

void Simulator::update_peak_metadata_estimate() {
    peak_metadata_bytes_ =
        std::max(peak_metadata_bytes_, current_metadata_estimate());
    last_metadata_capacity_ = active_metadata_capacity();
}

void Simulator::note_metadata_capacity_change() {
    if (active_metadata_capacity() != last_metadata_capacity_) {
        const uint64_t old_map_bytes =
            static_cast<uint64_t>(last_metadata_capacity_) *
            (sizeof(uint64_t) +
             (config_.placement == PlacementKind::SEPBIT
                  ? sizeof(SepBITBlockInfo)
                  : (config_.placement == PlacementKind::MINOS)
                        ? sizeof(AdaptiveBlockInfo)
                  :  sizeof(BasicBlockInfo)));
        // FlatHashMap growth temporarily owns both old and new arrays.
        peak_metadata_bytes_ = std::max(
            peak_metadata_bytes_,
            current_metadata_estimate() + old_map_bytes);
        last_metadata_capacity_ = active_metadata_capacity();
    }
}

void Simulator::check_invariants(bool full_physical_check) const {
    if (adaptive_policy() && adaptive_unit_stamp_.size() != segment_count_) {
        throw std::logic_error("adaptive segment seal-age table has wrong geometry");
    }
    std::vector<uint8_t> membership(segment_count_, 0);
    std::vector<uint8_t> dirty_membership(segment_count_, 0);
    uint64_t summed_valid = 0;

    for (size_t index = 0; index < free_segment_ids_.size(); ++index) {
        const uint32_t id = free_segment_ids_[index];
        if (id >= segment_count_ || membership[id] != 0) {
            throw std::logic_error("Free-segment container has an out-of-range or duplicate ID");
        }
        membership[id] = 1;
        const SegmentMeta& segment = segments_[id];
        if (segment.state != SegmentState::FREE ||
            segment.used_blocks != 0 ||
            segment.valid_blocks != 0 ||
            segment.invalid_blocks != 0 ||
            segment.dirty_position != INVALID_SEGMENT) {
            throw std::logic_error("Free-segment state or counters are not zero");
        }
    }

    for (size_t index = 0; index < sealed_segment_ids_.size(); ++index) {
        const uint32_t id = sealed_segment_ids_[index];
        if (id >= segment_count_ || membership[id] != 0) {
            throw std::logic_error("Sealed-segment container has an out-of-range or duplicate ID");
        }
        membership[id] = 2;
        const SegmentMeta& segment = segments_[id];
        if (segment.state != SegmentState::SEALED || segment.sealed_position != index) {
            throw std::logic_error("Inconsistent sealed state or position");
        }

    }

    for (size_t index = 0; index < dirty_segment_ids_.size(); ++index) {
        const uint32_t id = dirty_segment_ids_[index];
        if (id >= segment_count_ || dirty_membership[id] != 0) {
            throw std::logic_error(
                "Dirty-segment container has an out-of-range or duplicate ID");
        }
        dirty_membership[id] = 1;
        const SegmentMeta& segment = segments_[id];
        if (segment.state != SegmentState::SEALED ||
            segment.invalid_blocks == 0 ||
            segment.dirty_position != index) {
            throw std::logic_error(
                "Inconsistent dirty state or position");
        }
    }

    for (size_t slot = 0; slot < open_segment_ids_.size(); ++slot) {
        const uint32_t id = open_segment_ids_[slot];
        if (!group_manager_.frontier_active(static_cast<uint32_t>(slot))) {
            if (id != INVALID_SEGMENT) {
                throw std::logic_error("inactive frontier owns an open segment");
            }
            continue;
        }
        if (id >= segment_count_ || membership[id] != 0) {
            throw std::logic_error("Open-segment container has an out-of-range or duplicate ID");
        }
        membership[id] = 3;
        const SegmentMeta& segment = segments_[id];
        if (segment.state != SegmentState::OPEN ||
            segment.open_slot != slot ||
            segment.dirty_position != INVALID_SEGMENT) {
            throw std::logic_error("Inconsistent open-segment state or slot");
        }
        if (segment.class_id !=
            group_manager_.class_for_frontier(static_cast<uint32_t>(slot))) {
            throw std::logic_error(
                "open segment class disagrees with group layout");
        }
    }

    for (uint32_t id = 0; id < segment_count_; ++id) {
        const SegmentMeta& segment = segments_[id];
        if (membership[id] == 0) {
            throw std::logic_error("Segment is missing from all state containers");
        }
        if (segment.state != SegmentState::FREE &&
            segment.used_blocks !=
                segment.valid_blocks + segment.invalid_blocks) {
            throw std::logic_error(
                "segment used != valid + invalid");
        }
        if (segment.used_blocks > config_.segment_size) {
            throw std::logic_error("Segment usage exceeds its capacity");
        }
        const bool should_be_dirty =
            segment.state == SegmentState::SEALED
            && segment.invalid_blocks > 0;
        if (should_be_dirty != (dirty_membership[id] != 0) ||
            should_be_dirty !=
                   (segment.dirty_position != INVALID_SEGMENT)) {
            throw std::logic_error(
                "Dirty index does not exactly cover sealed segments containing invalid pages");
        }

        if (full_physical_check) {
            uint64_t slot_valid = 0;
            uint64_t slot_invalid = 0;
            const uint64_t base = segment_base(id);
            for (uint32_t offset = 0;
                 offset < segment.used_blocks; ++offset) {
                const uint64_t pba = base + offset;
                const uint64_t vba =
                    physical_slots_[static_cast<size_t>(pba)];
                if (vba == INVALID_VBA) {
                    ++slot_invalid;
                    continue;
                }
                if (metadata_pba(vba) != pba) {
                    throw std::logic_error(
                        "Used physical slot lacks a matching metadata back-reference");
                }
                ++slot_valid;
            }
            if (segment.state != SegmentState::FREE &&
                (slot_valid != segment.valid_blocks || slot_invalid != segment.invalid_blocks)) {
                throw std::logic_error(
                    "Physical valid and invalid slot counts differ from segment counters");
            }
        }
        summed_valid += segment.valid_blocks;
    }

    const uint64_t pending_entries =
        pending_rewrite_vba_ == INVALID_VBA ? 0ULL : 1ULL;
    if (summed_valid + pending_entries != active_metadata_size()) {
        throw std::logic_error(
            "sum(segment.valid) + pending_rewrite != metadata.size");
    }
    if (config_.placement == PlacementKind::SEPGC &&
        (sepgc_host_stream_appends_ !=
             prefill_writes_ + user_writes_ + migration_writes_ || sepgc_gc_stream_appends_ != gc_writes_)) {
        throw std::logic_error(
            "SepGC user and GC stream write counts differ from their write origins");
    }

    if (full_physical_check) {
        uint64_t visited_metadata = 0;
        if (config_.placement == PlacementKind::SEPBIT) {
            sepbit_metadata_.for_each(
                [&](uint64_t vba, const SepBITBlockInfo& info) {
                    if (vba == pending_rewrite_vba_) {
                        if (info.pba != INVALID_PBA) {
                            throw std::logic_error(
                                "Pending rewrite still holds a valid PBA");
                        }
                    } else {
                        validate_metadata_entry(vba, info.pba);
                    }
                    ++visited_metadata;
                });
        } else if (config_.placement == PlacementKind::MINOS) {
            adaptive_metadata_.for_each(
                [&](uint64_t vba, const AdaptiveBlockInfo& info) {
                    if (vba == pending_rewrite_vba_) {
                        if (info.pba != INVALID_PBA) {
                            throw std::logic_error(
                                "pending adaptive rewrite still owns a PBA");
                        }
                    } else {
                        validate_metadata_entry(vba, info.pba);
                        const uint32_t segment_id = static_cast<uint32_t>(
                            info.pba / config_.segment_size);
                        if (segments_[segment_id].class_id == 0 ||
                            info.policy_state.group + 1 !=
                                segments_[segment_id].class_id) {
                            throw std::logic_error(
                                "adaptive page group disagrees with physical segment: vba=" +
                                std::to_string(vba) + ", page_group=" +
                                std::to_string(info.policy_state.group) +
                                ", segment_class=" +
                                std::to_string(segments_[segment_id].class_id));
                        }
                    }
                    ++visited_metadata;
                });
        } else {
            basic_metadata_.for_each(
                [&](uint64_t vba, const BasicBlockInfo& info) {
                    if (vba == pending_rewrite_vba_) {
                        if (info.pba != INVALID_PBA) {
                            throw std::logic_error(
                                "Pending rewrite still holds a valid PBA");
                        }
                    } else {
                        validate_metadata_entry(vba, info.pba);
                    }
                    ++visited_metadata;
                });
        }
        if (visited_metadata != active_metadata_size()) {
            throw std::logic_error("Metadata iterator count is inconsistent");
        }
    }
    std::vector<uint8_t> sealed_classes;
    sealed_classes.reserve(sealed_segment_ids_.size());
    for (size_t index = 0; index < sealed_segment_ids_.size(); ++index) {
        sealed_classes.push_back(
            segments_[sealed_segment_ids_[index]].class_id);
    }
    group_manager_.validate_counts(sealed_classes);
}

void Simulator::validate_metadata_entry(
    uint64_t vba,
    uint64_t pba) const {
    if (pba == INVALID_PBA || pba >= physical_slots_.size()) {
        throw std::logic_error("Metadata PBA is invalid or out of range");
    }
    const uint32_t segment_id =
        static_cast<uint32_t>(pba / config_.segment_size);
    const uint32_t offset =
        static_cast<uint32_t>(pba % config_.segment_size);
    const SegmentMeta& segment = segments_[segment_id];
    if (segment.state == SegmentState::FREE || offset >= segment.used_blocks) {
        throw std::logic_error(
            "Metadata PBA does not reference a used, allocated slot");
    }
    if (physical_slots_[static_cast<size_t>(pba)] != vba) {
        throw std::logic_error("Metadata VBA differs from the physical slot VBA");
    }
}

}  // namespace wasp

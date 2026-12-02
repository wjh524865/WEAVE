#include "ssd_policy/minos/Policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace wasp {
namespace ssd_policy {
namespace minos {

PolicyConfig::PolicyConfig()
    : user_virtual_streams(MINOS_USER_VIRTUAL_STREAMS),
      gc_virtual_streams(MINOS_GC_VIRTUAL_STREAMS),
      physical_streams(MINOS_PHYSICAL_STREAMS),
      recluster_segment_writes(8), pages_per_segment(0), total_segments(0) {}

PolicyState::PolicyState()
    : write_clock(0), reclusterings(0), virtual_to_physical(),
      slot_generation(), writes(), invalidations(), user_quantiles(),
      gc_quantiles() {}

Policy::Policy(const PolicyConfig& config)
    : config_(config), write_clock_(0), reclusterings_(0), user_quantiles_(),
      gc_quantiles_(), virtual_to_physical_(MINOS_VIRTUAL_STREAMS, 0),
      slot_generation_(config.total_segments, std::numeric_limits<uint64_t>::max()),
      writes_(static_cast<size_t>(MINOS_VIRTUAL_STREAMS) * config.total_segments, 0),
      invalidations_(static_cast<size_t>(MINOS_VIRTUAL_STREAMS) * config.total_segments, 0) {
    if (config_.user_virtual_streams != MINOS_USER_VIRTUAL_STREAMS ||
        config_.gc_virtual_streams != MINOS_GC_VIRTUAL_STREAMS ||
        config_.physical_streams != MINOS_PHYSICAL_STREAMS ||
        config_.recluster_segment_writes == 0 || config_.pages_per_segment == 0 ||
        config_.total_segments == 0) {
        throw std::invalid_argument("invalid MINOS paper-policy configuration");
    }
    for (uint32_t boundary = 1; boundary < MINOS_USER_VIRTUAL_STREAMS; ++boundary) {
        user_quantiles_.push_back(QuantileEstimator(
            static_cast<double>(boundary) / MINOS_USER_VIRTUAL_STREAMS));
    }
    for (uint32_t boundary = 1; boundary < MINOS_GC_VIRTUAL_STREAMS; ++boundary) {
        gc_quantiles_.push_back(QuantileEstimator(
            static_cast<double>(boundary) / MINOS_GC_VIRTUAL_STREAMS));
    }
    recluster();
    reclusterings_ = 0;
}

void Policy::begin_measurement(uint64_t logical_pages) {
    (void)logical_pages;
    write_clock_ = 0;
    reclusterings_ = 0;
    user_quantiles_.clear();
    gc_quantiles_.clear();
    for (uint32_t boundary = 1; boundary < MINOS_USER_VIRTUAL_STREAMS; ++boundary) {
        user_quantiles_.push_back(QuantileEstimator(
            static_cast<double>(boundary) / MINOS_USER_VIRTUAL_STREAMS));
    }
    for (uint32_t boundary = 1; boundary < MINOS_GC_VIRTUAL_STREAMS; ++boundary) {
        gc_quantiles_.push_back(QuantileEstimator(
            static_cast<double>(boundary) / MINOS_GC_VIRTUAL_STREAMS));
    }
    std::fill(slot_generation_.begin(), slot_generation_.end(),
              std::numeric_limits<uint64_t>::max());
    std::fill(writes_.begin(), writes_.end(), 0);
    std::fill(invalidations_.begin(), invalidations_.end(), 0);
    recluster();
    reclusterings_ = 0;
}

AdaptivePageState Policy::prefill_state() const {
    AdaptivePageState page;
    const uint32_t virtual_stream = MINOS_USER_VIRTUAL_STREAMS - 1;
    page.group = virtual_to_physical_[virtual_stream];
    page.category = virtual_stream;
    page.frequency_bits = static_cast<uint8_t>(virtual_stream);
    return page;
}

uint32_t Policy::classify(
    uint64_t interval,
    std::vector<QuantileEstimator>* estimators,
    uint32_t base_stream) {
    if (estimators == NULL) {
        throw std::invalid_argument("MINOS quantile estimator set is null");
    }
    for (size_t index = 0; index < estimators->size(); ++index) {
        (*estimators)[index].observe(static_cast<double>(interval));
    }
    std::vector<double> boundaries;
    boundaries.reserve(estimators->size());
    for (size_t index = 0; index < estimators->size(); ++index) {
        boundaries.push_back((*estimators)[index].estimate());
    }
    // Independent constant-space P-squared estimators can transiently cross
    // during bootstrap. A CDF's quantile boundaries are ordered by definition.
    std::sort(boundaries.begin(), boundaries.end());
    uint32_t bucket = 0;
    while (bucket < boundaries.size() &&
           static_cast<double>(interval) > boundaries[bucket]) {
        ++bucket;
    }
    return base_stream + bucket;
}

void Policy::prepare_slot(uint64_t absolute_slot) {
    const size_t column = static_cast<size_t>(absolute_slot % config_.total_segments);
    if (slot_generation_[column] == absolute_slot) {
        return;
    }
    slot_generation_[column] = absolute_slot;
    for (uint32_t stream = 0; stream < MINOS_VIRTUAL_STREAMS; ++stream) {
        const size_t index = static_cast<size_t>(stream) * config_.total_segments + column;
        writes_[index] = 0;
        invalidations_[index] = 0;
    }
}

void Policy::record_write(uint32_t virtual_stream, uint64_t absolute_clock) {
    if (virtual_stream >= MINOS_VIRTUAL_STREAMS) {
        throw std::logic_error("MINOS write selected an invalid virtual stream");
    }
    const uint64_t slot = absolute_clock / config_.pages_per_segment;
    prepare_slot(slot);
    const size_t index = static_cast<size_t>(virtual_stream) * config_.total_segments +
        static_cast<size_t>(slot % config_.total_segments);
    ++writes_[index];
}

void Policy::record_stream_invalidation(
    uint32_t virtual_stream,
    uint64_t write_clock) {
    if (virtual_stream >= MINOS_VIRTUAL_STREAMS || write_clock > write_clock_) {
        throw std::logic_error("MINOS page metadata is invalid");
    }
    const uint64_t slot = write_clock / config_.pages_per_segment;
    const size_t column = static_cast<size_t>(slot % config_.total_segments);
    if (slot_generation_[column] != slot) {
        return;
    }
    const size_t index =
        static_cast<size_t>(virtual_stream) * config_.total_segments + column;
    ++invalidations_[index];
}

void Policy::record_current_copy_invalidation(const AdaptivePageState& page) {
    // ID-Vector describes physical writes. Exactly one physical copy is live:
    // initially the user write, then the most recent GC write after relocation.
    // Closing only category/last_ingress prevents counting the original user
    // write again when the same logical version is relocated multiple times.
    if ((page.flags & TRACKED_COPY) == 0) {
        return;
    }
    if (page.category >= MINOS_VIRTUAL_STREAMS ||
        page.last_ingress > write_clock_) {
        throw std::logic_error("MINOS tracked-copy metadata is invalid");
    }
    record_stream_invalidation(page.category, page.last_ingress);
}

void Policy::observe_invalidation(const AdaptivePageState&) {
    // External D is the project's source-side physical removal primitive (for
    // example after a cluster migration), not evidence of a later host update.
    // MINOS ID-Vector feedback is closed by host overwrite or in-device GC,
    // while project-level migration deliberately preserves policy state.
}

AdaptivePlacement Policy::place(const IngressPageView& input) {
    AdaptivePlacement result;
    if (input.kind == AdaptiveIngressKind::Prefill) {
        result.page_state = prefill_state();
        result.group = result.page_state.group;
        return result;
    }
    if (input.kind == AdaptiveIngressKind::Migration) {
        if (!input.previous.present) {
            result.page_state = prefill_state();
            result.group = result.page_state.group;
            return result;
        }
        if (input.previous.policy_state.category >= MINOS_VIRTUAL_STREAMS) {
            throw std::logic_error("MINOS migration has invalid prior page state");
        }
        result.page_state = input.previous.policy_state;
        result.group = virtual_to_physical_[result.page_state.category];
        result.page_state.group = result.group;
        return result;
    }

    AdaptivePageState page;
    uint32_t virtual_stream = MINOS_USER_VIRTUAL_STREAMS - 1;
    if (input.previous.present) {
        const AdaptivePageState& previous = input.previous.policy_state;
        record_current_copy_invalidation(previous);
        if ((previous.flags & USER_VALID) != 0) {
            if (previous.first_ingress > write_clock_ ||
                previous.frequency_bits >= MINOS_USER_VIRTUAL_STREAMS) {
                throw std::logic_error("MINOS user-history metadata is invalid");
            }
            const uint64_t interval = write_clock_ - previous.first_ingress;
            const uint32_t target = classify(interval, &user_quantiles_, 0);
            const uint32_t prior = previous.frequency_bits;
            virtual_stream = target > prior ? prior + 1 :
                (target < prior ? prior - 1 : prior);
        }
    }
    page.flags = USER_VALID | TRACKED_COPY;
    page.first_ingress = write_clock_;
    page.last_ingress = write_clock_;
    page.category = virtual_stream;
    page.frequency_bits = static_cast<uint8_t>(virtual_stream);
    page.group = virtual_to_physical_[virtual_stream];
    record_write(virtual_stream, write_clock_);
    ++write_clock_;
    maybe_recluster();
    result.group = page.group;
    result.page_state = page;
    return result;
}

AdaptivePlacement Policy::relocate(const GcPageView& input) {
    AdaptivePageState page = input.policy_state;
    if (page.last_ingress > write_clock_) {
        throw std::logic_error("MINOS GC-history metadata is invalid");
    }
    // Relocation retires the source physical copy before creating its GC copy.
    // This is an ID-Vector invalidation even though the logical LBA remains
    // live. The current-copy metadata ensures each physical write closes once.
    record_current_copy_invalidation(page);
    // Algorithm 2 computes both user and GC predictions from the most recent
    // user-write time. lastGCWriteTime tracks the current copy, but it is not
    // the GC predictor's origin in the published pseudocode.
    const uint64_t interval = (page.flags & USER_VALID) != 0
        ? write_clock_ - page.first_ingress
        : write_clock_;
    const uint32_t virtual_stream = classify(
        interval, &gc_quantiles_, MINOS_USER_VIRTUAL_STREAMS);
    page.flags |= TRACKED_COPY;
    page.last_ingress = write_clock_;
    page.category = virtual_stream;
    page.group = virtual_to_physical_[virtual_stream];
    record_write(virtual_stream, write_clock_);
    // MINOS logical time is host-write volume. Relocation closes the old copy
    // and writes the new copy in the current host slot, but must not make the
    // workload appear older or advance the reclustering clock.
    AdaptivePlacement result;
    result.group = page.group;
    result.page_state = page;
    return result;
}

uint64_t Policy::aggregate(
    const std::vector<uint64_t>& values,
    const std::vector<uint32_t>& streams,
    uint64_t slot) const {
    const size_t column = static_cast<size_t>(slot % config_.total_segments);
    if (slot_generation_[column] != slot) {
        return 0;
    }
    uint64_t total = 0;
    for (size_t index = 0; index < streams.size(); ++index) {
        total += values[static_cast<size_t>(streams[index]) * config_.total_segments + column];
    }
    return total;
}

double Policy::distance(
    const std::vector<uint32_t>& left,
    const std::vector<uint32_t>& right) const {
    if (write_clock_ == 0) {
        return 0.0;
    }
    const uint64_t newest = (write_clock_ - 1) / config_.pages_per_segment;
    const uint64_t history = std::min<uint64_t>(config_.total_segments, newest + 1);
    const double alpha = 1.0 - 1.0 / static_cast<double>(config_.total_segments);
    double weight = 1.0;
    double total = 0.0;
    for (uint64_t age = 0; age < history; ++age) {
        const uint64_t slot = newest - age;
        const uint64_t left_writes = aggregate(writes_, left, slot);
        const uint64_t right_writes = aggregate(writes_, right, slot);
        const uint64_t denominator = left_writes + right_writes;
        if (denominator != 0) {
            const uint64_t left_invalid = aggregate(invalidations_, left, slot);
            const uint64_t right_invalid = aggregate(invalidations_, right, slot);
            const double cross_left = static_cast<double>(left_writes) * right_invalid;
            const double cross_right = static_cast<double>(right_writes) * left_invalid;
            total += std::fabs(cross_left - cross_right) /
                static_cast<double>(denominator) * weight;
        }
        weight *= alpha;
    }
    return total;
}

void Policy::recluster() {
    std::vector<std::vector<uint32_t> > clusters;
    for (uint32_t stream = 0; stream < MINOS_VIRTUAL_STREAMS; ++stream) {
        clusters.push_back(std::vector<uint32_t>(1, stream));
    }
    while (clusters.size() > MINOS_PHYSICAL_STREAMS) {
        size_t selected = 0;
        double selected_distance = distance(clusters[0], clusters[1]);
        for (size_t index = 1; index + 1 < clusters.size(); ++index) {
            const double candidate = distance(clusters[index], clusters[index + 1]);
            if (candidate < selected_distance) {
                selected = index;
                selected_distance = candidate;
            }
        }
        clusters[selected].insert(
            clusters[selected].end(),
            clusters[selected + 1].begin(), clusters[selected + 1].end());
        clusters.erase(clusters.begin() + static_cast<std::ptrdiff_t>(selected + 1));
    }
    for (size_t physical = 0; physical < clusters.size(); ++physical) {
        for (size_t member = 0; member < clusters[physical].size(); ++member) {
            virtual_to_physical_[clusters[physical][member]] =
                static_cast<uint32_t>(physical);
        }
    }
    ++reclusterings_;
}

void Policy::maybe_recluster() {
    const uint64_t period = static_cast<uint64_t>(config_.recluster_segment_writes) *
        config_.pages_per_segment;
    if (period != 0 && write_clock_ % period == 0) {
        recluster();
    }
}

VictimSelection Policy::choose_victim(const GroupRuntimeView& groups) const {
    if (groups.sealed_segments.size() < MINOS_PHYSICAL_STREAMS) {
        throw std::logic_error("MINOS victim view is incomplete");
    }
    return VictimSelection(
        0, MINOS_PHYSICAL_STREAMS - 1, VictimRule::CostBenefitLinear);
}

void Policy::observe_victim(
    const VictimCandidateView& victim,
    uint64_t copied_pages,
    ReclaimReason reason) {
    (void)victim;
    (void)copied_pages;
    (void)reason;
}





std::string Policy::state_summary() const {
    std::ostringstream output;
    output << "clock=" << write_clock_
           << ";reclusterings=" << reclusterings_
           << ";mapping=";
    for (size_t index = 0; index < virtual_to_physical_.size(); ++index) {
        output << (index == 0 ? "" : ",") << virtual_to_physical_[index];
    }
    output << ";user_samples="
           << (user_quantiles_.empty() ? 0 : user_quantiles_[0].observations())
           << ";gc_samples="
           << (gc_quantiles_.empty() ? 0 : gc_quantiles_[0].observations());
    return output.str();
}

uint64_t Policy::estimated_state_bytes() const {
    return static_cast<uint64_t>(virtual_to_physical_.capacity()) * sizeof(uint32_t) +
        static_cast<uint64_t>(slot_generation_.capacity()) * sizeof(uint64_t) +
        static_cast<uint64_t>(writes_.capacity()) * sizeof(uint64_t) +
        static_cast<uint64_t>(invalidations_.capacity()) * sizeof(uint64_t) +
        static_cast<uint64_t>(user_quantiles_.capacity() + gc_quantiles_.capacity()) *
            sizeof(QuantileEstimator);
}

PolicyState Policy::checkpoint_state() const {
    PolicyState state;
    state.write_clock = write_clock_;
    state.reclusterings = reclusterings_;
    state.virtual_to_physical = virtual_to_physical_;
    state.slot_generation = slot_generation_;
    state.writes = writes_;
    state.invalidations = invalidations_;
    for (size_t index = 0; index < user_quantiles_.size(); ++index) {
        state.user_quantiles.push_back(user_quantiles_[index].state());
    }
    for (size_t index = 0; index < gc_quantiles_.size(); ++index) {
        state.gc_quantiles.push_back(gc_quantiles_[index].state());
    }
    return state;
}

void Policy::restore(const PolicyState& state) {
    const size_t cells = static_cast<size_t>(MINOS_VIRTUAL_STREAMS) *
        config_.total_segments;
    if (state.virtual_to_physical.size() != MINOS_VIRTUAL_STREAMS ||
        state.slot_generation.size() != config_.total_segments ||
        state.writes.size() != cells || state.invalidations.size() != cells ||
        state.user_quantiles.size() != MINOS_USER_VIRTUAL_STREAMS - 1 ||
        state.gc_quantiles.size() != MINOS_GC_VIRTUAL_STREAMS - 1) {
        throw std::invalid_argument("invalid MINOS checkpoint dimensions");
    }
    for (size_t index = 0; index < state.virtual_to_physical.size(); ++index) {
        if (state.virtual_to_physical[index] >= MINOS_PHYSICAL_STREAMS) {
            throw std::invalid_argument("invalid MINOS checkpoint mapping");
        }
    }
    write_clock_ = state.write_clock;
    reclusterings_ = state.reclusterings;
    virtual_to_physical_ = state.virtual_to_physical;
    slot_generation_ = state.slot_generation;
    writes_ = state.writes;
    invalidations_ = state.invalidations;
    for (size_t index = 0; index < user_quantiles_.size(); ++index) {
        user_quantiles_[index].restore(state.user_quantiles[index]);
    }
    for (size_t index = 0; index < gc_quantiles_.size(); ++index) {
        gc_quantiles_[index].restore(state.gc_quantiles[index]);
    }
}

}  // namespace minos
}  // namespace ssd_policy
}  // namespace wasp

#pragma once

#include "ssd_policy/AdaptiveGroupPolicy.hpp"
#include "ssd_policy/minos/QuantileEstimator.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace wasp {
namespace ssd_policy {
namespace minos {

static const uint32_t MINOS_USER_VIRTUAL_STREAMS = 12;
static const uint32_t MINOS_GC_VIRTUAL_STREAMS = 4;
static const uint32_t MINOS_VIRTUAL_STREAMS = 16;
static const uint32_t MINOS_PHYSICAL_STREAMS = 6;

struct PolicyConfig {
    uint32_t user_virtual_streams;
    uint32_t gc_virtual_streams;
    uint32_t physical_streams;
    uint32_t recluster_segment_writes;
    uint32_t pages_per_segment;
    uint32_t total_segments;

    PolicyConfig();
};

struct PolicyState {
    // Logical time in 4-KiB host-written pages; GC and migration do not advance it.
    uint64_t write_clock;
    uint64_t reclusterings;
    std::vector<uint32_t> virtual_to_physical;
    std::vector<uint64_t> slot_generation;
    std::vector<uint64_t> writes;
    std::vector<uint64_t> invalidations;
    std::vector<QuantileState> user_quantiles;
    std::vector<QuantileState> gc_quantiles;

    PolicyState();
};

class Policy : public AdaptiveGroupPolicy {
public:
    explicit Policy(const PolicyConfig& config);

    const char* name() const override { return "minos"; }
    uint32_t max_frontiers() const override { return MINOS_PHYSICAL_STREAMS; }
    uint64_t ingress_clock() const override { return write_clock_; }
    void begin_measurement(uint64_t logical_pages) override;
    bool stamps_units_at_open() const override { return false; }
    AdaptivePlacement place(const IngressPageView& input) override;
    AdaptivePlacement relocate(const GcPageView& input) override;
    VictimSelection choose_victim(const GroupRuntimeView& groups) const override;
    void observe_victim(
        const VictimCandidateView& victim,
        uint64_t copied_pages,
        ReclaimReason reason) override;
    void observe_invalidation(const AdaptivePageState& page) override;
    std::string state_summary() const override;

    const std::vector<uint32_t>& virtual_to_physical() const {
        return virtual_to_physical_;
    }
    uint64_t reclusterings() const { return reclusterings_; }
    uint64_t estimated_state_bytes() const;
    PolicyState checkpoint_state() const;
    void restore(const PolicyState& state);

private:
    static const uint32_t USER_VALID = 1U << 0;
    static const uint32_t TRACKED_COPY = 1U << 1;

    PolicyConfig config_;
    uint64_t write_clock_;  // 4-KiB host-write clock.
    uint64_t reclusterings_;
    std::vector<QuantileEstimator> user_quantiles_;
    std::vector<QuantileEstimator> gc_quantiles_;
    std::vector<uint32_t> virtual_to_physical_;
    std::vector<uint64_t> slot_generation_;
    std::vector<uint64_t> writes_;
    std::vector<uint64_t> invalidations_;

    uint32_t classify(
        uint64_t interval, std::vector<QuantileEstimator>* estimators,
        uint32_t base_stream);
    void record_write(uint32_t virtual_stream, uint64_t absolute_clock);
    void record_stream_invalidation(uint32_t virtual_stream, uint64_t write_clock);
    void record_current_copy_invalidation(const AdaptivePageState& page);
    void prepare_slot(uint64_t absolute_slot);
    void maybe_recluster();
    void recluster();
    double distance(
        const std::vector<uint32_t>& left,
        const std::vector<uint32_t>& right) const;
    uint64_t aggregate(
        const std::vector<uint64_t>& values,
        const std::vector<uint32_t>& streams,
        uint64_t slot) const;
    AdaptivePageState prefill_state() const;
};

}  // namespace minos
}  // namespace ssd_policy
}  // namespace wasp

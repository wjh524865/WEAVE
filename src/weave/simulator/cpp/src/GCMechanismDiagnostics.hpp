#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace wasp {

// Optional, experiment-facing GC instrumentation.  The simulator owns no
// instance unless both diagnostic CLI paths are supplied, so normal replay
// does not allocate label maps, per-band counters, or result accumulators.
class GCMechanismDiagnostics {
public:
    GCMechanismDiagnostics(
        const std::string& labels_path,
        const std::string& output_path,
        uint32_t physical_segment_count,
        uint32_t physical_segment_size);

    void record_append(uint32_t physical_segment_id, uint64_t vba);
    void record_victim(
        uint32_t physical_segment_id,
        uint8_t source_class,
        uint32_t used_pages,
        uint32_t live_pages,
        uint32_t invalid_pages,
        uint64_t seal_age_writes,
        const uint64_t* physical_slots);
    void reset_physical_segment(uint32_t physical_segment_id);
    // Victims after this call are also accumulated in the measurement view.
    void begin_measurement();
    void write_result(uint64_t simulator_gc_writes) const;

private:
    static const uint32_t SUPPORT_DIMENSIONS = 17;
    static const uint32_t MIXING_BUCKETS = 10;
    static const uint32_t AGE_BUCKETS = 65;
    // Native class ids 1..13 cover SepGC (2), SepBIT (6) and the adaptive
    static const uint32_t MAX_CLASSES = 13;

    struct BandSupport {
        std::array<uint32_t, SUPPORT_DIMENSIONS> counts;
        uint32_t labeled_pages;
        uint32_t unknown_pages;

        BandSupport();
        void clear();
    };

    struct MixingBucket {
        uint64_t victims;
        uint64_t copied_pages;
        uint64_t reclaimed_pages;
        uint64_t live_pages;

        MixingBucket();
    };

    struct SourceStats {
        uint64_t victims;
        uint64_t copied_pages;
        uint64_t reclaimed_pages;
        uint64_t erased_pages;
        uint64_t fill_labeled_pages;
        uint64_t fill_unknown_pages;
        uint64_t survivor_labeled_pages;
        uint64_t survivor_unknown_pages;
        long double fill_mixing_weighted_sum;
        long double fill_mixing_weight;
        long double survivor_mixing_weighted_sum;
        long double survivor_mixing_weight;
        std::array<uint64_t, AGE_BUCKETS> seal_age_log2_hist;
        std::array<MixingBucket, MIXING_BUCKETS> fill_mixing_buckets;
        // Pages per label bit: written into the victim, and copied out of it.
        std::array<uint64_t, SUPPORT_DIMENSIONS> fill_bit_pages;
        std::array<uint64_t, SUPPORT_DIMENSIONS> survivor_bit_pages;

        SourceStats();
    };
    typedef std::array<SourceStats, MAX_CLASSES + 1> SourceTable;

    std::string output_path_;
    uint32_t physical_segment_size_;
    std::unordered_map<uint32_t, uint32_t> volume_segment_counts_;
    std::unordered_map<uint64_t, uint32_t> support_masks_;
    std::vector<BandSupport> band_support_;
    SourceTable sources_;
    SourceTable measurement_sources_;
    bool measuring_;
    uint64_t labeled_appends_;
    uint64_t unknown_appends_;

    static void write_sources(std::ostream& output, const SourceTable& table);
    uint32_t support_mask(uint64_t vba, bool* known) const;
    static double normalized_mixing(
        const std::array<uint32_t, SUPPORT_DIMENSIONS>& counts,
        uint32_t labeled_pages);
    static uint32_t mixing_bucket(double value);
    static uint32_t age_bucket(uint64_t age);
};

}  // namespace wasp

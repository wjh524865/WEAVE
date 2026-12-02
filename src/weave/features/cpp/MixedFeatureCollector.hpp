#pragma once

#include "CanonicalTemp.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wasp_features {

struct MixedFeatureConfig {
    int64_t time_start_us;
    int64_t time_end_us;
    uint64_t window_seconds;
    uint64_t bit_quantiles;
    uint64_t expected_wss;

    MixedFeatureConfig();
};

struct MixedFeatureSource {
    size_t source_index;
    bool has_disk;
    uint64_t numeric_disk_id;
    std::string disk_id;
    std::string temp_path;
};

struct MixedFeatureSummary {
    bool enabled;
    uint64_t total_blocks;
    uint64_t input_requests;
    uint64_t tracked_vbas;
    uint64_t invalidation_count;
    uint64_t window_size_seconds;
    double avg_request_size;
    double sequential_ratio;
    std::vector<uint64_t> write_blocks_per_window;
    std::vector<uint64_t> bit_invalidation_times;
    std::vector<double> bit_cdf_probs;

    MixedFeatureSummary();
};

std::vector<wasp_trace::CanonicalTempSource> make_canonical_temp_sources(
    const std::vector<MixedFeatureSource>& sources);

class MixedFeatureCollector {
public:
    explicit MixedFeatureCollector(const MixedFeatureConfig& config);
    ~MixedFeatureCollector();

    void feed(const wasp_trace::CanonicalTempRecord& record);
    MixedFeatureSummary finish();

    uint64_t total_blocks() const;
    uint64_t input_requests() const;
    uint64_t tracked_vbas() const;
    uint64_t invalidation_count() const;

private:
    int64_t time_start_us_;
    int64_t time_end_us_;
    uint64_t window_seconds_;
    uint64_t window_us_;
    uint64_t quantiles_;
    uint64_t block_index_;
    uint64_t request_count_;
    uint64_t sequential_count_;
    bool have_previous_end_;
    uint64_t previous_lba_end_;
    std::vector<uint64_t> window_counts_;

    class Impl;
    std::unique_ptr<Impl> impl_;

    MixedFeatureCollector(const MixedFeatureCollector&);
    MixedFeatureCollector& operator=(const MixedFeatureCollector&);
};

void print_mixed_features_json(const MixedFeatureSummary& summary);

}  // namespace wasp_features

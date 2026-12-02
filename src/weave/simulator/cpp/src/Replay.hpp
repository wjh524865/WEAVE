#pragma once

#include "MixedFeatureCollector.hpp"
#include "Simulator.hpp"

#include <cstdint>
#include <string>

namespace wasp {

struct ReplayTiming {
    uint64_t total_ns;
    uint64_t manifest_parse_ns;
    uint64_t prefill_replay_ns;
    uint64_t measurement_source_ns;
    uint64_t feature_feed_ns;
    uint64_t feature_finalize_ns;
    uint64_t prefill_dispatch_ns;
    uint64_t measurement_dispatch_ns;
    uint64_t prefill_records;
    uint64_t prefill_blocks;
    uint64_t measurement_records;
    uint64_t measurement_blocks;

    ReplayTiming();
};

struct ReplayResult {
    ReplayTiming timing;
    wasp_features::MixedFeatureSummary mixed_features;
};

ReplayResult run_replay(
    const std::string& manifest_path,
    Simulator& simulator);

}  // namespace wasp

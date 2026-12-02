#pragma once

#include "SegmentEventSpool.hpp"

namespace wasp_features {

struct TurnoverInvalidationTimelineConfig : SegmentSpoolConfig {
    std::string output_path, slots_path, stats_path;
    uint64_t reference_wss_pages = 0;
    uint64_t slot_wss_numerator = 1;
    uint64_t slot_wss_denominator = 10;
    uint64_t max_age_slots = 0;
    uint64_t jobs = 1;
    uint64_t max_partition_bytes = 536870912;
};

void build_turnover_invalidation_timeline(
    const TurnoverInvalidationTimelineConfig&);

}  // namespace wasp_features

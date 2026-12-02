#pragma once

#include "Simulator.hpp"

#include <cstdint>

namespace wasp {

struct CheckpointSelectionResult {
    uint64_t checkpoint_read_bytes;
    uint64_t metadata_entries_scanned;
    uint64_t selection_rows;
    uint64_t selected_live_pages;
    uint64_t selected_extent_records;
    uint64_t selected_extent_write_bytes;

    CheckpointSelectionResult();
};

// Read checkpoint-v2 metadata directly. This path intentionally avoids
// constructing the FTL physical-slot array and live-page hash table because a
// migration only needs the pages of the Segments present in the current plan.
CheckpointSelectionResult extract_selected_live_pages(
    const Config& config);

}  // namespace wasp

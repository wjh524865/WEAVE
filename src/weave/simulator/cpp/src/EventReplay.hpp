#pragma once

#include "Simulator.hpp"

#include <cstdint>

namespace wasp {

struct EventReplayResult {
    uint64_t records;
    uint64_t prefill_source_pages;
    uint64_t prefill_pages;
    uint64_t host_pages;
    uint64_t measurement_start_host_pages;
    bool phase_counts_valid;
    SimulatorCounters before;
    SimulatorCounters warmup_after;
    SimulatorCounters after;
    uint64_t checkpoint_load_ns;
    uint64_t event_processing_ns;
    uint64_t checkpoint_save_ns;
    uint64_t total_ns;
    uint64_t checkpoint_read_bytes;
    uint64_t event_read_bytes;
    uint64_t checkpoint_write_bytes;
    uint64_t live_page_index_write_bytes;
    uint64_t live_count_write_bytes;

    EventReplayResult();
};

EventReplayResult run_event_replay(
    const Config& config,
    Simulator& simulator);

}  // namespace wasp

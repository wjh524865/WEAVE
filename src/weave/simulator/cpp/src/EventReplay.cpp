#include "EventReplay.hpp"
#include "trace/cpp/SSDEvents.hpp"

#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>

namespace wasp {

namespace {

uint64_t elapsed_nanoseconds(
    const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
}

uint64_t file_size(const std::string& path) {
    if (path.empty()) {
        return 0;
    }
    std::ifstream input(path.c_str(), std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot stat SSD replay file: " + path);
    }
    const std::streampos size = input.tellg();
    if (size < 0) {
        throw std::runtime_error("cannot stat SSD replay file: " + path);
    }
    return static_cast<uint64_t>(size);
}

}  // namespace

EventReplayResult::EventReplayResult()
    : records(0), prefill_source_pages(0), prefill_pages(0), host_pages(0),
      measurement_start_host_pages(0), phase_counts_valid(false),
      before(), warmup_after(), after(), checkpoint_load_ns(0),
      event_processing_ns(0), checkpoint_save_ns(0), total_ns(0),
      checkpoint_read_bytes(0), event_read_bytes(0),
      checkpoint_write_bytes(0), live_page_index_write_bytes(0),
      live_count_write_bytes(0) {}

EventReplayResult run_event_replay(
    const Config& config,
    Simulator& simulator) {

    if (config.event_files.empty() || (config.checkpoint_out.empty() && !config.discard_final_state)) {
        throw std::invalid_argument("event replay paths are incomplete");
    }
    const std::chrono::steady_clock::time_point total_started =
        std::chrono::steady_clock::now();
    const std::chrono::steady_clock::time_point load_started =
        std::chrono::steady_clock::now();
    EventReplayResult result;
    if (!config.prefill_event_files.empty()) {
        for (std::size_t index = 0;
             index < config.prefill_event_files.size(); ++index) {
            trace::SSDEventReader prefill(config.prefill_event_files[index]);
            trace::SSDEvent event;
            while (prefill.next(event)) {
                if (event.kind != 1) {
                    throw std::runtime_error(
                        "event prefill must contain host writes only");
                }
                result.prefill_source_pages += event.length_4k;
                result.prefill_pages += simulator.process_prefill_union_batch(
                    event.volume_id, event.lba_4k, event.length_4k);
            }
        }

        simulator.begin_measurement(result.prefill_pages);
    } else if (config.checkpoint_in.empty()) {
        simulator.begin_measurement(0);
    } else {
        simulator.load_checkpoint(config.checkpoint_in);
    }

    result.checkpoint_load_ns = elapsed_nanoseconds(load_started);
    result.checkpoint_read_bytes = file_size(config.checkpoint_in);
    result.before = simulator.counters();
    for (std::size_t index = 0; index < config.event_files.size(); ++index) {
        result.event_read_bytes += file_size(config.event_files[index]);
    }
    for (std::size_t index = 0;
         index < config.prefill_event_files.size(); ++index) {
        result.event_read_bytes += file_size(config.prefill_event_files[index]);
    }
    if (config.measurement_start_host_pages_set) {
        result.measurement_start_host_pages =
            config.measurement_start_host_pages;
        result.phase_counts_valid = true;

        if (result.measurement_start_host_pages == 0) {
            result.warmup_after = result.before;
        }
    }
    const std::chrono::steady_clock::time_point events_started =
        std::chrono::steady_clock::now();
    if (!result.phase_counts_valid || result.measurement_start_host_pages == 0) {
        simulator.begin_gc_exposure_measurement();
    }
    bool have_external_invalidations = false;
    for (std::size_t file_index = 0;
         file_index < config.event_files.size(); ++file_index) {
        const std::string& event_file = config.event_files[file_index];
        trace::SSDEventReader input(event_file);
        trace::SSDEvent event;
        while (input.next(event)) {
            simulator.record_ru_event(event.kind,event.volume_id,event.lba_4k,event.length_4k);
            if (!config.prefill_event_files.empty() && !config.prefill_online_events && event.kind != 1) {
                throw std::runtime_error(
                    "prefilled event replay accepts host writes only");
            }
            if (event.kind == 1) {
                uint64_t consumed = 0;
                while (consumed < event.length_4k) {
                    if (result.phase_counts_valid && result.host_pages == result.measurement_start_host_pages) {
                        result.warmup_after = simulator.counters();
                        simulator.begin_gc_exposure_measurement();
                    }
                    uint64_t length = event.length_4k - consumed;
                    if (result.phase_counts_valid && result.host_pages < result.measurement_start_host_pages) {
                        const uint64_t until_boundary =
                            result.measurement_start_host_pages - result.host_pages;
                        if (length > until_boundary) {
                            length = until_boundary;
                        }
                    }
                    if (!config.prefill_event_files.empty() && !config.prefill_online_events) {
                        simulator.process_measurement_batch(
                            event.volume_id,
                            event.lba_4k + consumed,
                            length);
                    } else {
                        simulator.process_online_host_batch(
                            event.volume_id,
                            event.lba_4k + consumed,
                            length);
                    }
                    consumed += length;
                    result.host_pages += length;
                }
            } else if (event.kind == 2) {
                simulator.process_migration_batch(event.volume_id, event.lba_4k, event.length_4k);
            } else {
                simulator.invalidate_batch(event.volume_id, event.lba_4k, event.length_4k);
                have_external_invalidations = true;
            }
            ++result.records;
        }
    }
    if (have_external_invalidations) {
        simulator.finish_external_invalidation_batch();
    }
    if (result.phase_counts_valid && result.host_pages <= result.measurement_start_host_pages) {
        throw std::runtime_error(
            "measurement boundary must leave at least one measurement host page");
    }

    result.event_processing_ns = elapsed_nanoseconds(events_started);

    result.after = simulator.counters();
    const std::chrono::steady_clock::time_point save_started =
        std::chrono::steady_clock::now();
    if (!config.discard_final_state) {
        simulator.save_checkpoint(
            config.checkpoint_out,
            config.live_pages_out,
            config.live_counts_layout,
            config.live_counts_out);
    }
    result.checkpoint_save_ns = elapsed_nanoseconds(save_started);
    result.checkpoint_write_bytes = file_size(config.checkpoint_out);
    result.live_page_index_write_bytes = file_size(config.live_pages_out);
    result.live_count_write_bytes = file_size(config.live_counts_out);
    result.total_ns = elapsed_nanoseconds(total_started);
    return result;
}

}  // namespace wasp

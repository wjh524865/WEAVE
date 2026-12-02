#include "EventReplay.hpp"
#include "CheckpointSelection.hpp"
#include "Replay.hpp"
#include "Simulator.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

uint64_t elapsed_nanoseconds(
    const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
}

double seconds(uint64_t nanoseconds) {
    return static_cast<double>(nanoseconds) / 1000000000.0;
}

void print_timing_json(
    const wasp::SimulatorTiming& simulator,
    const wasp::ReplayTiming& replay,
    uint64_t config_parse_ns,
    uint64_t simulator_initialize_ns,
    uint64_t finish_ns,
    uint64_t total_ns) {
    const uint64_t measurement_host_only_ns =
        simulator.measurement_apply_ns > simulator.gc_batch_ns
            ? simulator.measurement_apply_ns - simulator.gc_batch_ns
            : 0;
    std::cout
        << std::setprecision(9)
        << "timing_json: {"
        << "\"schema\":\"ssd-simulator-timing-v1\""
        << ",\"input_mode\":\"file_replay\""
        << ",\"total_seconds\":" << seconds(total_ns)
        << ",\"config_parse_seconds\":" << seconds(config_parse_ns)
        << ",\"simulator_initialize_seconds\":"
        << seconds(simulator_initialize_ns)
        << ",\"finish_seconds\":" << seconds(finish_ns)
        << ",\"prefill_validation_seconds\":"
        << seconds(simulator.prefill_validation_ns)
        << ",\"prefill_apply_seconds\":"
        << seconds(simulator.prefill_apply_ns)
        << ",\"phase_transition_seconds\":"
        << seconds(simulator.phase_transition_ns)
        << ",\"measurement_validation_seconds\":"
        << seconds(simulator.measurement_validation_ns)
        << ",\"measurement_apply_seconds\":"
        << seconds(simulator.measurement_apply_ns)
        << ",\"measurement_host_only_seconds\":"
        << seconds(measurement_host_only_ns)
        << ",\"gc_total_seconds\":" << seconds(simulator.gc_batch_ns)
        << ",\"gc_victim_selection_inclusive_seconds\":"
        << seconds(simulator.gc_victim_selection_inclusive_ns)
        << ",\"gc_perform_seconds\":"
        << seconds(simulator.gc_perform_ns)
        << ",\"gc_migration_seconds\":"
        << seconds(simulator.gc_migration_ns)
        << ",\"gc_release_seconds\":"
        << seconds(simulator.gc_release_ns)
        << ",\"gc_invariant_seconds\":"
        << seconds(simulator.gc_invariant_ns)
        << ",\"prefill_records\":" << replay.prefill_records
        << ",\"prefill_blocks\":" << replay.prefill_blocks
        << ",\"measurement_records\":" << replay.measurement_records
        << ",\"measurement_blocks\":" << replay.measurement_blocks
        << ",\"gc_batch_calls\":" << simulator.gc_batch_calls
        << ",\"gc_victim_selection_calls\":"
        << simulator.gc_victim_selection_calls
        << ",\"gc_candidate_scans\":" << simulator.gc_candidate_scans
        << ",\"gc_victims_reclaimed\":"
        << simulator.gc_victims_reclaimed
        << ",\"replay_total_seconds\":" << seconds(replay.total_ns)
        << ",\"manifest_parse_seconds\":"
        << seconds(replay.manifest_parse_ns)
        << ",\"prefill_replay_seconds\":"
        << seconds(replay.prefill_replay_ns)
        << ",\"measurement_source_seconds\":"
        << seconds(replay.measurement_source_ns)
        << ",\"feature_feed_seconds\":"
        << seconds(replay.feature_feed_ns)
        << ",\"feature_finalize_seconds\":"
        << seconds(replay.feature_finalize_ns)
        << "}\n";
}

void print_event_replay_json(const wasp::EventReplayResult& result) {
    std::cout
        << "event_replay_json: {"
        << "\"schema\":\"wasp-ssd-event-result-v1\""
        << ",\"records\":" << result.records
        << ",\"prefill_source_pages\":" << result.prefill_source_pages
        << ",\"prefill_pages\":" << result.prefill_pages
        << ",\"host_pages\":" << result.host_pages
        << ",\"host_write_blocks\":"
        << result.after.host_writes - result.before.host_writes
        << ",\"migration_write_blocks\":"
        << result.after.migration_writes - result.before.migration_writes
        << ",\"gc_write_blocks\":"
        << result.after.gc_writes - result.before.gc_writes
        << ",\"invalidated_pages\":"
        << result.after.invalidated_pages - result.before.invalidated_pages
        << ",\"live_pages_before\":" << result.before.live_pages
        << ",\"live_pages_after\":" << result.after.live_pages
        << ",\"phase_counts_valid\":"
        << (result.phase_counts_valid ? "true" : "false")
        << ",\"measurement_start_host_pages\":"
        << result.measurement_start_host_pages;
    if (result.phase_counts_valid) {
        std::cout
            << ",\"warmup_host_write_blocks\":"
            << result.warmup_after.host_writes - result.before.host_writes
            << ",\"warmup_gc_write_blocks\":"
            << result.warmup_after.gc_writes - result.before.gc_writes
            << ",\"warmup_live_pages_after\":"
            << result.warmup_after.live_pages
            << ",\"measurement_host_write_blocks\":"
            << result.after.host_writes - result.warmup_after.host_writes
            << ",\"measurement_gc_write_blocks\":"
            << result.after.gc_writes - result.warmup_after.gc_writes
            << ",\"measurement_live_pages_before\":"
            << result.warmup_after.live_pages
            << ",\"measurement_live_pages_after\":"
            << result.after.live_pages;
    }
    std::cout
        << "}\n";
}

void print_event_timing_json(
    const wasp::SimulatorTiming& simulator,
    const wasp::EventReplayResult& replay,
    uint64_t config_parse_ns,
    uint64_t simulator_initialize_ns,
    uint64_t finish_ns,
    uint64_t total_ns) {
    const uint64_t measurement_host_only_ns =
        simulator.measurement_apply_ns > simulator.gc_batch_ns
            ? simulator.measurement_apply_ns - simulator.gc_batch_ns
            : 0;
    std::cout
        << std::setprecision(9)
        << "event_timing_json: {"
        << "\"schema\":\"ssd-simulator-event-timing-v1\""
        << ",\"input_mode\":\"binary_event_replay\""
        << ",\"total_seconds\":" << seconds(total_ns)
        << ",\"config_parse_seconds\":" << seconds(config_parse_ns)
        << ",\"simulator_initialize_seconds\":"
        << seconds(simulator_initialize_ns)
        << ",\"checkpoint_load_seconds\":"
        << seconds(replay.checkpoint_load_ns)
        << ",\"event_processing_seconds\":"
        << seconds(replay.event_processing_ns)
        << ",\"checkpoint_save_seconds\":"
        << seconds(replay.checkpoint_save_ns)
        << ",\"event_replay_total_seconds\":" << seconds(replay.total_ns)
        << ",\"finish_seconds\":" << seconds(finish_ns)
        << ",\"measurement_apply_seconds\":"
        << seconds(simulator.measurement_apply_ns)
        << ",\"measurement_host_only_seconds\":"
        << seconds(measurement_host_only_ns)
        << ",\"gc_total_seconds\":" << seconds(simulator.gc_batch_ns)
        << ",\"gc_victim_selection_inclusive_seconds\":"
        << seconds(simulator.gc_victim_selection_inclusive_ns)
        << ",\"gc_perform_seconds\":" << seconds(simulator.gc_perform_ns)
        << ",\"gc_migration_seconds\":"
        << seconds(simulator.gc_migration_ns)
        << ",\"gc_release_seconds\":" << seconds(simulator.gc_release_ns)
        << ",\"gc_invariant_seconds\":"
        << seconds(simulator.gc_invariant_ns)
        << ",\"gc_batch_calls\":" << simulator.gc_batch_calls
        << ",\"gc_candidate_scans\":" << simulator.gc_candidate_scans
        << ",\"gc_victims_reclaimed\":" << simulator.gc_victims_reclaimed
        << ",\"checkpoint_read_bytes\":" << replay.checkpoint_read_bytes
        << ",\"event_read_bytes\":" << replay.event_read_bytes
        << ",\"checkpoint_write_bytes\":" << replay.checkpoint_write_bytes
        << ",\"live_page_index_write_bytes\":"
        << replay.live_page_index_write_bytes
        << ",\"live_count_write_bytes\":" << replay.live_count_write_bytes
        << "}\n";
}

void print_checkpoint_selection_json(
    const wasp::CheckpointSelectionResult& result) {
    std::cout
        << "checkpoint_selection_json: {"
        << "\"schema\":\"wasp-ssd-checkpoint-selection-v1\""
        << ",\"checkpoint_read_bytes\":" << result.checkpoint_read_bytes
        << ",\"metadata_entries_scanned\":"
        << result.metadata_entries_scanned
        << ",\"selection_rows\":" << result.selection_rows
        << ",\"selected_live_pages\":" << result.selected_live_pages
        << ",\"selected_extent_records\":"
        << result.selected_extent_records
        << ",\"selected_extent_write_bytes\":"
        << result.selected_extent_write_bytes
        << "}\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const std::chrono::steady_clock::time_point run_started =
            std::chrono::steady_clock::now();

        const std::chrono::steady_clock::time_point config_started =
            std::chrono::steady_clock::now();
        const wasp::Config config = wasp::parse_arguments(argc, argv);
        const uint64_t config_parse_ns =
            elapsed_nanoseconds(config_started);

        if (!config.checkpoint_extract.empty()) {
            print_checkpoint_selection_json(
                wasp::extract_selected_live_pages(config));
            return 0;
        }

        const std::chrono::steady_clock::time_point initialize_started =
            std::chrono::steady_clock::now();
        wasp::Simulator simulator(config);
        const uint64_t simulator_initialize_ns =
            elapsed_nanoseconds(initialize_started);

        wasp::ReplayResult replay;
        wasp::EventReplayResult event_replay;
        if (!config.checkpoint_inspect.empty()) {
            simulator.load_checkpoint(config.checkpoint_inspect);
            if (!config.live_pages_out.empty()) {
                simulator.write_live_pages(config.live_pages_out);
            }
            if (!config.live_counts_out.empty()) {
                simulator.write_live_counts(
                    config.live_counts_layout,
                    config.live_counts_out);
            }
            std::cout
                << "checkpoint_inspection_json: {"
                << "\"schema\":\"wasp-ssd-checkpoint-inspection-v1\""
                << ",\"live_pages\":" << simulator.counters().live_pages
                << "}\n";
            return 0;
        } else if (!config.replay_manifest.empty()) {
            replay = wasp::run_replay(config.replay_manifest, simulator);
        } else {
            event_replay = wasp::run_event_replay(config, simulator);
        }

        const std::chrono::steady_clock::time_point finish_started =
            std::chrono::steady_clock::now();
        simulator.finish_and_print();
        const uint64_t finish_ns = elapsed_nanoseconds(finish_started);

        if (!config.replay_manifest.empty()) {
            wasp_features::print_mixed_features_json(replay.mixed_features);
            print_timing_json(
                simulator.timing(),
                replay.timing,
                config_parse_ns,
                simulator_initialize_ns,
                finish_ns,
                elapsed_nanoseconds(run_started));
        } else {
            print_event_replay_json(event_replay);
            print_event_timing_json(
                simulator.timing(),
                event_replay,
                config_parse_ns,
                simulator_initialize_ns,
                finish_ns,
                elapsed_nanoseconds(run_started));
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}

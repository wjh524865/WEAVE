#include "CanonicalTemp.hpp"
#include "MixedFeatureCollector.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

const char* const FEATURE_MANIFEST_SCHEMA = "wasp-mixed-feature-replay-v1";
const size_t FEATURE_BATCH_RECORDS = 4096;

uint64_t elapsed_nanoseconds(
    const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
}

double seconds(uint64_t nanoseconds) {
    return static_cast<double>(nanoseconds) / 1000000000.0;
}

uint64_t checked_add(uint64_t left, uint64_t right, const char* label) {
    if (right > std::numeric_limits<uint64_t>::max() - left) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left + right;
}

struct FeatureManifest {
    wasp_features::MixedFeatureConfig config;
    size_t source_count;
    std::vector<wasp_features::MixedFeatureSource> sources;

    FeatureManifest() : source_count(0) {}
};

struct Arguments {
    std::string manifest_path;
    uint64_t progress_interval_seconds;

    Arguments() : progress_interval_seconds(0) {}
};

Arguments parse_arguments(int argc, char* argv[]) {
    Arguments args;
    for (int index = 1; index < argc; ++index) {
        const std::string key = argv[index];
        if (key == "--feature-manifest" && index + 1 < argc) {
            args.manifest_path = argv[++index];
        } else if (
            key == "--progress-interval-seconds" && index + 1 < argc
        ) {
            args.progress_interval_seconds =
                wasp_trace::parse_decimal_u64(
                    argv[++index],
                    "--progress-interval-seconds");
        } else {
            throw std::runtime_error(
                "unknown or missing-value argument: " + key);
        }
    }
    if (args.manifest_path.empty()) {
        throw std::runtime_error("--feature-manifest is required");
    }
    return args;
}

FeatureManifest read_manifest(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open mixed feature manifest: " + path);
    }
    std::string line;
    if (!std::getline(input, line) || line != FEATURE_MANIFEST_SCHEMA) {
        throw std::runtime_error(
            "unsupported mixed feature manifest schema: " + path);
    }
    FeatureManifest manifest;
    bool have_start = false;
    bool have_end = false;
    bool have_window = false;
    bool have_quantiles = false;
    bool have_wss = false;
    bool have_count = false;
    size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            throw std::runtime_error(
                "blank mixed feature manifest line " +
                std::to_string(line_number));
        }
        const std::vector<std::string> fields =
            wasp_trace::split_tab_fields(line);
        const std::string& key = fields[0];
        if (key == "time_start" && fields.size() == 2 && !have_start) {
            manifest.config.time_start_us =
                wasp_trace::parse_trace_timestamp_us(
                    wasp_trace::decode_hex_text(fields[1]),
                    "manifest time_start");
            have_start = true;
        } else if (key == "time_end" && fields.size() == 2 && !have_end) {
            manifest.config.time_end_us =
                wasp_trace::parse_trace_timestamp_us(
                    wasp_trace::decode_hex_text(fields[1]),
                    "manifest time_end");
            have_end = true;
        } else if (
            key == "window_seconds" && fields.size() == 2 && !have_window
        ) {
            manifest.config.window_seconds =
                wasp_trace::parse_decimal_u64(fields[1], key);
            have_window = true;
        } else if (
            key == "bit_quantiles" && fields.size() == 2 && !have_quantiles
        ) {
            manifest.config.bit_quantiles =
                wasp_trace::parse_decimal_u64(fields[1], key);
            have_quantiles = true;
        } else if (key == "expected_wss" && fields.size() == 2 && !have_wss) {
            manifest.config.expected_wss =
                wasp_trace::parse_decimal_u64(fields[1], key);
            have_wss = true;
        } else if (key == "source_count" && fields.size() == 2 && !have_count) {
            const uint64_t value =
                wasp_trace::parse_decimal_u64(fields[1], key);
            if (value > std::numeric_limits<size_t>::max()) {
                throw std::runtime_error("source_count exceeds size_t");
            }
            manifest.source_count = static_cast<size_t>(value);
            have_count = true;
        } else if (key == "source" && fields.size() == 6) {
            const uint64_t raw_index =
                wasp_trace::parse_decimal_u64(fields[1], "source index");
            if (raw_index != manifest.sources.size()) {
                throw std::runtime_error(
                    "mixed feature source indices must be contiguous and ordered");
            }
            wasp_features::MixedFeatureSource source;
            source.source_index = static_cast<size_t>(raw_index);
            source.has_disk = true;
            source.numeric_disk_id =
                wasp_trace::parse_decimal_u64(fields[2], "numeric disk id");
            source.disk_id = wasp_trace::decode_hex_text(fields[3]);
            source.temp_path = wasp_trace::decode_hex_text(fields[4]);
            const std::string mode = fields[5];
            if (mode != "4k") {
                throw std::runtime_error(
                    "mixed feature replay only accepts canonical 4 KiB sources");
            }
            manifest.sources.push_back(source);
        } else {
            throw std::runtime_error(
                "invalid or duplicate mixed feature manifest field at line " +
                std::to_string(line_number));
        }
    }
    if (
        !have_start || !have_end || !have_window || !have_quantiles ||
        !have_wss || !have_count
    ) {
        throw std::runtime_error(
            "mixed feature manifest is missing required fields");
    }
    if (manifest.sources.size() != manifest.source_count) {
        throw std::runtime_error(
            "mixed feature manifest source_count mismatch");
    }
    if (
        manifest.config.time_end_us < manifest.config.time_start_us ||
        manifest.config.window_seconds == 0 ||
        manifest.config.bit_quantiles == 0
    ) {
        throw std::runtime_error("invalid mixed feature manifest configuration");
    }
    return manifest;
}

void print_progress_json(
    const wasp_features::MixedFeatureCollector& collector,
    uint64_t accepted_records,
    uint64_t elapsed_ns) {
    std::cerr << std::setprecision(9)
              << "feature_progress_json: {"
              << "\"seen_request_count\":" << accepted_records
              << ",\"accepted_request_count\":" << accepted_records
              << ",\"filtered_before_count\":0"
              << ",\"filtered_after_count\":0"
              << ",\"input_request_count\":" << collector.input_requests()
              << ",\"input_blocks\":" << collector.total_blocks()
              << ",\"completed_update_intervals\":"
              << collector.invalidation_count()
              << ",\"tracked_logical_blocks\":" << collector.tracked_vbas()
              << ",\"elapsed_seconds\":" << seconds(elapsed_ns)
              << "}\n";
}

void print_timing_json(
    uint64_t total_ns,
    uint64_t manifest_parse_ns,
    uint64_t measurement_source_ns,
    uint64_t feature_feed_ns,
    uint64_t feature_finalize_ns,
    uint64_t measurement_records,
    uint64_t measurement_blocks,
    size_t source_count,
    uint64_t expected_wss) {
    std::cout << std::setprecision(9)
              << "timing_json: {"
              << "\"schema\":\"mixed-feature-replay-timing-v1\""
              << ",\"collection_mode\":\"cpp-feature-replay\""
              << ",\"total_seconds\":" << seconds(total_ns)
              << ",\"manifest_parse_seconds\":"
              << seconds(manifest_parse_ns)
              << ",\"measurement_source_seconds\":"
              << seconds(measurement_source_ns)
              << ",\"feature_feed_seconds\":"
              << seconds(feature_feed_ns)
              << ",\"feature_finalize_seconds\":"
              << seconds(feature_finalize_ns)
              << ",\"measurement_records\":" << measurement_records
              << ",\"measurement_blocks\":" << measurement_blocks
              << ",\"source_count\":" << source_count
              << ",\"expected_wss\":" << expected_wss
              << "}\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const std::chrono::steady_clock::time_point total_started =
            std::chrono::steady_clock::now();
        const Arguments args = parse_arguments(argc, argv);

        const std::chrono::steady_clock::time_point manifest_started =
            std::chrono::steady_clock::now();
        const FeatureManifest manifest = read_manifest(args.manifest_path);
        const uint64_t manifest_parse_ns =
            elapsed_nanoseconds(manifest_started);

        wasp_features::MixedFeatureCollector collector(manifest.config);
        const std::vector<wasp_trace::CanonicalTempSource> sources =
            wasp_features::make_canonical_temp_sources(manifest.sources);
        wasp_trace::CanonicalTempMerger measurement(
            sources,
            manifest.config.time_start_us,
            manifest.config.time_end_us);
        std::vector<wasp_trace::CanonicalTempRecord> batch;
        batch.reserve(FEATURE_BATCH_RECORDS);

        uint64_t measurement_source_ns = 0;
        uint64_t feature_feed_ns = 0;
        uint64_t measurement_records = 0;
        uint64_t measurement_blocks = 0;
        uint64_t last_progress_ns = 0;
        const uint64_t progress_interval_ns =
            args.progress_interval_seconds * 1000000000ULL;
        bool exhausted = false;
        while (!exhausted) {
            batch.clear();
            const std::chrono::steady_clock::time_point source_started =
                std::chrono::steady_clock::now();
            while (batch.size() < FEATURE_BATCH_RECORDS) {
                wasp_trace::CanonicalTempRecord record;
                if (!measurement.next(record)) {
                    exhausted = true;
                    break;
                }
                batch.push_back(record);
            }
            measurement_source_ns += elapsed_nanoseconds(source_started);
            if (batch.empty()) {
                continue;
            }

            const std::chrono::steady_clock::time_point feature_started =
                std::chrono::steady_clock::now();
            for (size_t index = 0; index < batch.size(); ++index) {
                const wasp_trace::CanonicalTempRecord& record = batch[index];
                collector.feed(record);
                ++measurement_records;
                measurement_blocks = checked_add(
                    measurement_blocks,
                    record.length,
                    "mixed feature measurement blocks");
            }
            feature_feed_ns += elapsed_nanoseconds(feature_started);

            const uint64_t elapsed_ns = elapsed_nanoseconds(total_started);
            if (
                progress_interval_ns > 0 &&
                elapsed_ns - last_progress_ns >= progress_interval_ns
            ) {
                print_progress_json(collector, measurement_records, elapsed_ns);
                last_progress_ns = elapsed_ns;
            }
        }

        const std::chrono::steady_clock::time_point finalize_started =
            std::chrono::steady_clock::now();
        const wasp_features::MixedFeatureSummary summary = collector.finish();
        const uint64_t feature_finalize_ns =
            elapsed_nanoseconds(finalize_started);
        wasp_features::print_mixed_features_json(summary);
        print_timing_json(
            elapsed_nanoseconds(total_started),
            manifest_parse_ns,
            measurement_source_ns,
            feature_feed_ns,
            feature_finalize_ns,
            measurement_records,
            measurement_blocks,
            manifest.source_count,
            manifest.config.expected_wss);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << "\n";
        return 1;
    }
}

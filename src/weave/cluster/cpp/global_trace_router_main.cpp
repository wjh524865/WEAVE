#include "GlobalTraceRouter.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

std::uint64_t parse_u64(const std::string& value, const std::string& option) {
    if (value.empty()) {
        throw std::runtime_error(option + " requires an unsigned integer");
    }
    std::uint64_t result = 0;
    for (std::size_t index = 0; index < value.size(); ++index) {
        const char ch = value[index];
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(option + " requires an unsigned integer");
        }
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (
            result >
            (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL
        ) {
            throw std::runtime_error(option + " overflows uint64");
        }
        result = result * 10ULL + digit;
    }
    return result;
}

bool parse_bool(const std::string& value, const std::string& option) {
    if (value == "0") {
        return false;
    }
    if (value == "1") {
        return true;
    }
    throw std::runtime_error(option + " requires 0 or 1");
}

std::string require_value(int argc, char** argv, int& index) {
    if (index + 1 >= argc) {
        throw std::runtime_error(std::string(argv[index]) + " requires a value");
    }
    ++index;
    return argv[index];
}

wasp_cluster::GlobalTraceRouterConfig parse_args(int argc, char** argv) {
    wasp_cluster::GlobalTraceRouterConfig config;
    for (int index = 1; index < argc; ++index) {
        const std::string option = argv[index];
        if (option == "--help") {
            std::cout
                << "Route: global_trace_router "
                << "(--trace PATH --byte-offset N | "
                << "--binary-trace PATH --record-index N) "
                << "--start-us N --end-us N --routing-input PATH "
                << "--output-dir PATH --stats-output PATH "
                << "--admissions-output PATH --temporal-output PATH "
                << "--burst-output PATH --bucket-us N "
                << "--emit-events 0|1 --emit-timestamps 0|1 --emit-burst 0|1 "
                << "[--drop-unassigned 0|1] "
                << "[--allow-replicated-owners 0|1] "
                << "[--progress-every-records N]\n"
                << "Prepare: global_trace_router --prepare-binary-cache "
                << "--trace PATH --binary-trace PATH --binary-burst PATH "
                << "--routing-input PATH --bucket-us N "
                << "[--progress-every-records N]\n";
            std::exit(0);
        } else if (option == "--trace") {
            config.trace_path = require_value(argc, argv, index);
        } else if (option == "--binary-trace") {
            config.binary_trace_path = require_value(argc, argv, index);
        } else if (option == "--binary-burst") {
            config.binary_burst_path = require_value(argc, argv, index);
        } else if (option == "--record-index") {
            config.record_index = parse_u64(
                require_value(argc, argv, index), option);
        } else if (option == "--prepare-binary-cache") {
            config.prepare_binary_cache = true;
        } else if (option == "--byte-offset") {
            config.byte_offset = parse_u64(
                require_value(argc, argv, index), option);
        } else if (option == "--start-us") {
            config.start_timestamp_us = parse_u64(
                require_value(argc, argv, index), option);
        } else if (option == "--end-us") {
            config.end_timestamp_us = parse_u64(
                require_value(argc, argv, index), option);
        } else if (option == "--routing-input") {
            config.routing_input_path = require_value(argc, argv, index);
        } else if (option == "--output-dir") {
            config.output_directory = require_value(argc, argv, index);
        } else if (option == "--stats-output") {
            config.stats_output_path = require_value(argc, argv, index);
        } else if (option == "--admissions-output") {
            config.admissions_output_path = require_value(argc, argv, index);
        } else if (option == "--temporal-output") {
            config.temporal_output_path = require_value(argc, argv, index);
        } else if (option == "--burst-output") {
            config.burst_output_path = require_value(argc, argv, index);
        } else if (option == "--bucket-us") {
            config.bucket_us = parse_u64(
                require_value(argc, argv, index), option);
        } else if (option == "--progress-every-records") {
            config.progress_every_records = parse_u64(
                require_value(argc, argv, index), option);
        } else if (option == "--emit-timestamps") {
            config.emit_timestamps = parse_bool(require_value(argc, argv, index), option);
        } else if (option == "--emit-events") {
            config.emit_events = parse_bool(
                require_value(argc, argv, index), option);
        } else if (option == "--emit-burst") {
            config.emit_burst = parse_bool(
                require_value(argc, argv, index), option);
        } else if (option == "--drop-unassigned") {
            config.drop_unassigned = parse_bool(
                require_value(argc, argv, index), option);
        } else if (option == "--allow-replicated-owners") {
            config.allow_replicated_owners = parse_bool(
                require_value(argc, argv, index), option);
        } else {
            throw std::runtime_error("unknown option: " + option);
        }
    }
    if (config.prepare_binary_cache) {
        if (
            config.trace_path.empty() || config.binary_trace_path.empty() ||
            config.binary_burst_path.empty() || config.routing_input_path.empty() ||
            config.bucket_us == 0
        ) {
            throw std::runtime_error(
                "binary-cache preparation requires trace, binary outputs, "
                "routing input, and bucket width");
        }
        return config;
    }
    if (
        (config.trace_path.empty() == config.binary_trace_path.empty()) ||
        config.routing_input_path.empty() ||
        config.output_directory.empty() || config.stats_output_path.empty() ||
        config.admissions_output_path.empty() ||
        config.temporal_output_path.empty() || config.bucket_us == 0 ||
        config.end_timestamp_us <= config.start_timestamp_us
    ) {
        throw std::runtime_error("missing or invalid global trace router options");
    }
    if (config.emit_burst && config.burst_output_path.empty()) {
        throw std::runtime_error("--emit-burst=1 requires --burst-output");
    }
    return config;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const wasp_cluster::GlobalTraceRouterConfig config = parse_args(argc, argv);
        if (config.prepare_binary_cache) {
            wasp_cluster::prepare_global_trace_binary_cache(config);
        } else {
            wasp_cluster::route_global_trace_epoch(config);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "global trace router error: " << error.what() << "\n";
        return 1;
    }
}

#ifndef WASP_TRACE_GLOBAL_TRACE_HPP
#define WASP_TRACE_GLOBAL_TRACE_HPP

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace wasp_trace {

const char GLOBAL_TRACE_HEADER[] =
    "# wasp-global-trace-v1 timestamp_unit=microseconds "
    "block_size_bytes=512 chunk_size_sectors=2048";

struct GlobalTraceRecord {
    std::uint64_t timestamp_us;
    std::uint64_t compact_volume_id;
    std::uint64_t lba_sectors;
    std::uint64_t length_sectors;
};

inline std::uint64_t parse_u64_span(
    const std::string& text,
    std::size_t begin,
    std::size_t end,
    const char* label) {
    if (begin == end) {
        throw std::runtime_error(std::string(label) + " is empty");
    }
    std::uint64_t value = 0;
    for (std::size_t index = begin; index < end; ++index) {
        const char ch = text[index];
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(
                std::string(label) + " is not an unsigned integer");
        }
        const std::uint64_t digit = static_cast<std::uint64_t>(ch - '0');
        if (
            value >
            (std::numeric_limits<std::uint64_t>::max() - digit) / 10ULL
        ) {
            throw std::runtime_error(std::string(label) + " overflows uint64");
        }
        value = value * 10ULL + digit;
    }
    return value;
}

inline GlobalTraceRecord parse_global_trace_record(const std::string& line) {
    const std::size_t first = line.find('\t');
    const std::size_t second = first == std::string::npos
        ? std::string::npos
        : line.find('\t', first + 1);
    const std::size_t third = second == std::string::npos
        ? std::string::npos
        : line.find('\t', second + 1);
    if (
        first == std::string::npos || second == std::string::npos ||
        third == std::string::npos ||
        line.find('\t', third + 1) != std::string::npos
    ) {
        throw std::runtime_error("global trace record does not have four fields");
    }
    GlobalTraceRecord record;
    record.timestamp_us = parse_u64_span(
        line, 0, first, "timestamp_us");
    record.compact_volume_id = parse_u64_span(
        line, first + 1, second, "compact_volume_id");
    record.lba_sectors = parse_u64_span(
        line, second + 1, third, "lba_sectors");
    record.length_sectors = parse_u64_span(
        line, third + 1, line.size(), "length_sectors");
    return record;
}

template <typename Visitor>
void scan_global_trace(const std::string& path, std::uint64_t progress_every,
                       const char* phase, Visitor visitor) {
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input) throw std::runtime_error("cannot open global trace: " + path);
    std::string line;
    if (!std::getline(input, line) || line != GLOBAL_TRACE_HEADER)
        throw std::runtime_error("invalid global trace header");
    std::uint64_t previous_timestamp = 0, previous_volume = 0, records = 0;
    bool have_previous = false;
    while (std::getline(input, line)) {
        GlobalTraceRecord record;
        try { record = parse_global_trace_record(line); }
        catch (const std::exception& error) {
            throw std::runtime_error("invalid global trace record at line " +
                std::to_string(records + 2) + ": " + error.what());
        }
        if (have_previous && (record.timestamp_us < previous_timestamp ||
            (record.timestamp_us == previous_timestamp && record.compact_volume_id < previous_volume)))
            throw std::runtime_error("global trace ordering regressed");
        previous_timestamp = record.timestamp_us;
        previous_volume = record.compact_volume_id;
        have_previous = true;
        ++records;
        if (progress_every && records % progress_every == 0)
            std::cerr << "[frozen-wss] " << phase << ": " << records << " source records\n";
        if (!visitor(record)) break;
    }
    if (input.bad()) throw std::runtime_error("global trace read failed");
}

}  // namespace wasp_trace

#endif

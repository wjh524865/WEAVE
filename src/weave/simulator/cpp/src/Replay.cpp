#include "Replay.hpp"

#include "CanonicalTemp.hpp"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wasp {
namespace {

const char* const REPLAY_MANIFEST_SCHEMA = "wasp-replay-v1";
const char* const PREFILL_HEADER_PREFIX = "# wasp-prefill-index-v1 ";
const size_t REPLAY_BATCH_RECORDS = 4096;

uint64_t elapsed_nanoseconds(
    const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
}

uint64_t checked_add(uint64_t left, uint64_t right, const char* label) {
    if (right > std::numeric_limits<uint64_t>::max() - left) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left + right;
}

uint64_t checked_mul(uint64_t left, uint64_t right, const char* label) {
    if (
        left != 0 &&
        right > std::numeric_limits<uint64_t>::max() / left
    ) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left * right;
}

uint8_t hex_nibble(char ch) {
    if (ch >= '0' && ch <= '9') {
        return static_cast<uint8_t>(ch - '0');
    }
    if (ch >= 'a' && ch <= 'f') {
        return static_cast<uint8_t>(ch - 'a' + 10);
    }
    if (ch >= 'A' && ch <= 'F') {
        return static_cast<uint8_t>(ch - 'A' + 10);
    }
    throw std::runtime_error("manifest contains invalid hexadecimal text");
}

void append_utf8(std::string& output, uint32_t codepoint) {
    if (codepoint <= 0x7F) {
        output.push_back(static_cast<char>(codepoint));
    } else if (codepoint <= 0x7FF) {
        output.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint <= 0xFFFF) {
        output.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else if (codepoint <= 0x10FFFF) {
        output.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
        output.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
    } else {
        throw std::runtime_error("invalid JSON Unicode codepoint");
    }
}

uint32_t parse_hex4(const std::string& line, size_t& position) {
    if (position + 4 > line.size()) {
        throw std::runtime_error("truncated JSON Unicode escape");
    }
    uint32_t value = 0;
    for (size_t index = 0; index < 4; ++index) {
        value = (value << 4) | hex_nibble(line[position++]);
    }
    return value;
}

void skip_json_space(const std::string& line, size_t& position) {
    while (
        position < line.size() &&
        (line[position] == ' ' || line[position] == '\t' ||
         line[position] == '\r' || line[position] == '\n')
    ) {
        ++position;
    }
}

std::string parse_json_string(const std::string& line, size_t& position) {
    skip_json_space(line, position);
    if (position >= line.size() || line[position++] != '"') {
        throw std::runtime_error("prefill extent requires a JSON string");
    }
    std::string value;
    while (position < line.size()) {
        const unsigned char ch = static_cast<unsigned char>(line[position++]);
        if (ch == '"') {
            return value;
        }
        if (ch != '\\') {
            if (ch < 0x20) {
                throw std::runtime_error("unescaped control byte in JSON string");
            }
            value.push_back(static_cast<char>(ch));
            continue;
        }
        if (position >= line.size()) {
            throw std::runtime_error("truncated JSON escape");
        }
        const char escaped = line[position++];
        switch (escaped) {
            case '"': value.push_back('"'); break;
            case '\\': value.push_back('\\'); break;
            case '/': value.push_back('/'); break;
            case 'b': value.push_back('\b'); break;
            case 'f': value.push_back('\f'); break;
            case 'n': value.push_back('\n'); break;
            case 'r': value.push_back('\r'); break;
            case 't': value.push_back('\t'); break;
            case 'u': {
                uint32_t codepoint = parse_hex4(line, position);
                if (codepoint >= 0xD800 && codepoint <= 0xDBFF) {
                    if (
                        position + 2 > line.size() || line[position] != '\\' ||
                        line[position + 1] != 'u'
                    ) {
                        throw std::runtime_error("missing low JSON surrogate");
                    }
                    position += 2;
                    const uint32_t low = parse_hex4(line, position);
                    if (low < 0xDC00 || low > 0xDFFF) {
                        throw std::runtime_error("invalid low JSON surrogate");
                    }
                    codepoint = 0x10000 + ((codepoint - 0xD800) << 10) +
                                (low - 0xDC00);
                } else if (codepoint >= 0xDC00 && codepoint <= 0xDFFF) {
                    throw std::runtime_error("unexpected low JSON surrogate");
                }
                append_utf8(value, codepoint);
                break;
            }
            default:
                throw std::runtime_error("unsupported JSON escape");
        }
    }
    throw std::runtime_error("unterminated JSON string");
}

uint64_t parse_json_u64(const std::string& line, size_t& position) {
    skip_json_space(line, position);
    const size_t start = position;
    while (
        position < line.size() && line[position] >= '0' &&
        line[position] <= '9'
    ) {
        ++position;
    }
    return wasp_trace::parse_decimal_u64(
        line.substr(start, position - start), "JSON integer");
}

void require_json_char(
    const std::string& line,
    size_t& position,
    char expected) {
    skip_json_space(line, position);
    if (position >= line.size() || line[position++] != expected) {
        throw std::runtime_error(
            std::string("prefill extent requires '") + expected + "'");
    }
}

struct SourceSpec {
    size_t source_index;
    bool has_disk;
    uint64_t numeric_disk_id;
    uint64_t unique_vbas;
    uint64_t extent_count;
    std::string disk_id;
    std::string temp_path;
    std::string prefill_path;
};

struct ReplayManifest {
    int64_t time_start_us;
    int64_t time_end_us;
    uint64_t window_seconds;
    uint64_t bit_quantiles;
    uint64_t expected_wss;
    bool emit_features;
    size_t source_count;
    std::vector<SourceSpec> sources;

    ReplayManifest()
        : time_start_us(0),
          time_end_us(0),
          window_seconds(0),
          bit_quantiles(0),
          expected_wss(0),
          emit_features(false),
          source_count(0) {}
};

ReplayManifest read_manifest(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open replay manifest: " + path);
    }
    std::string line;
    if (!std::getline(input, line) || line != REPLAY_MANIFEST_SCHEMA) {
        throw std::runtime_error("unsupported replay manifest schema: " + path);
    }
    ReplayManifest manifest;
    bool have_start = false;
    bool have_end = false;
    bool have_window = false;
    bool have_quantiles = false;
    bool have_wss = false;
    bool have_emit = false;
    bool have_count = false;
    size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            throw std::runtime_error(
                "blank replay manifest line " + std::to_string(line_number));
        }
        const std::vector<std::string> fields =
            wasp_trace::split_tab_fields(line);
        const std::string& key = fields[0];
        if (key == "time_start" && fields.size() == 2 && !have_start) {
            manifest.time_start_us = wasp_trace::parse_trace_timestamp_us(
                wasp_trace::decode_hex_text(fields[1]),
                "manifest time_start");
            have_start = true;
        } else if (key == "time_end" && fields.size() == 2 && !have_end) {
            manifest.time_end_us = wasp_trace::parse_trace_timestamp_us(
                wasp_trace::decode_hex_text(fields[1]),
                "manifest time_end");
            have_end = true;
        } else if (
            key == "window_seconds" && fields.size() == 2 && !have_window
        ) {
            manifest.window_seconds =
                wasp_trace::parse_decimal_u64(fields[1], key);
            have_window = true;
        } else if (
            key == "bit_quantiles" && fields.size() == 2 && !have_quantiles
        ) {
            manifest.bit_quantiles =
                wasp_trace::parse_decimal_u64(fields[1], key);
            have_quantiles = true;
        } else if (key == "expected_wss" && fields.size() == 2 && !have_wss) {
            manifest.expected_wss =
                wasp_trace::parse_decimal_u64(fields[1], key);
            have_wss = true;
        } else if (key == "emit_features" && fields.size() == 2 && !have_emit) {
            const uint64_t value =
                wasp_trace::parse_decimal_u64(fields[1], key);
            if (value > 1) {
                throw std::runtime_error("emit_features must be 0 or 1");
            }
            manifest.emit_features = value == 1;
            have_emit = true;
        } else if (key == "source_count" && fields.size() == 2 && !have_count) {
            const uint64_t value =
                wasp_trace::parse_decimal_u64(fields[1], key);
            if (value > std::numeric_limits<size_t>::max()) {
                throw std::runtime_error("source_count exceeds size_t");
            }
            manifest.source_count = static_cast<size_t>(value);
            have_count = true;
        } else if (key == "source" && fields.size() == 9) {
            const uint64_t raw_index = wasp_trace::parse_decimal_u64(
                fields[1], "source index");
            if (raw_index != manifest.sources.size()) {
                throw std::runtime_error(
                    "replay source indices must be contiguous and ordered");
            }
            SourceSpec spec;
            spec.source_index = static_cast<size_t>(raw_index);
            spec.has_disk = fields[2] != "-";
            spec.numeric_disk_id =
                spec.has_disk
                    ? wasp_trace::parse_decimal_u64(
                          fields[2], "numeric disk id")
                    : 0;
            if (spec.has_disk && spec.numeric_disk_id > MAX_DISK_NUM) {
                throw std::runtime_error("numeric disk id exceeds 24-bit range");
            }
            spec.unique_vbas = wasp_trace::parse_decimal_u64(
                fields[3], "source unique_vbas");
            spec.extent_count = wasp_trace::parse_decimal_u64(
                fields[4], "source extent_count");
            spec.disk_id = wasp_trace::decode_hex_text(fields[5]);
            spec.temp_path = wasp_trace::decode_hex_text(fields[6]);
            spec.prefill_path = wasp_trace::decode_hex_text(fields[7]);
            const std::string mode = fields[8];
            if (mode != "4k") {
                throw std::runtime_error(
                    "replay only accepts canonical 4 KiB sources");
            }
            if (spec.has_disk != !spec.disk_id.empty()) {
                throw std::runtime_error("source disk id presence is inconsistent");
            }
            if (!spec.has_disk && (spec.unique_vbas != 0 || spec.extent_count != 0)) {
                throw std::runtime_error("empty-disk source has non-zero prefill counts");
            }
            manifest.sources.push_back(spec);
        } else {
            throw std::runtime_error(
                "invalid or duplicate replay manifest field at line " +
                std::to_string(line_number));
        }
    }
    if (
        !have_start || !have_end || !have_window || !have_quantiles ||
        !have_wss || !have_emit || !have_count
    ) {
        throw std::runtime_error("replay manifest is missing required fields");
    }
    if (manifest.sources.size() != manifest.source_count) {
        throw std::runtime_error("replay manifest source_count mismatch");
    }
    if (manifest.sources.empty()) {
        throw std::runtime_error("replay requires at least one source");
    }
    if (
        manifest.time_end_us < manifest.time_start_us ||
        manifest.window_seconds == 0 || manifest.bit_quantiles == 0
    ) {
        throw std::runtime_error("invalid replay time/feature configuration");
    }
    if (
        manifest.bit_quantiles > std::numeric_limits<size_t>::max() ||
        manifest.expected_wss > std::numeric_limits<size_t>::max()
    ) {
        throw std::runtime_error(
            "replay feature configuration exceeds size_t");
    }
    checked_mul(
        manifest.window_seconds, 1000000ULL, "window microseconds");
    uint64_t profile_wss = 0;
    for (size_t index = 0; index < manifest.sources.size(); ++index) {
        profile_wss = checked_add(
            profile_wss, manifest.sources[index].unique_vbas,
            "manifest profile WSS");
    }
    if (profile_wss != manifest.expected_wss) {
        throw std::runtime_error("manifest expected_wss does not match source sum");
    }
    return manifest;
}

std::vector<wasp_features::MixedFeatureSource> measurement_feature_sources(
    const ReplayManifest& manifest) {
    std::vector<wasp_features::MixedFeatureSource> sources;
    sources.reserve(manifest.sources.size());
    for (size_t index = 0; index < manifest.sources.size(); ++index) {
        const SourceSpec& spec = manifest.sources[index];
        wasp_features::MixedFeatureSource source;
        source.source_index = spec.source_index;
        source.has_disk = spec.has_disk;
        source.numeric_disk_id = spec.numeric_disk_id;
        source.disk_id = spec.disk_id;
        source.temp_path = spec.temp_path;
        sources.push_back(source);
    }
    return sources;
}

struct PrefillExtentRecord {
    uint64_t disk_num;
    uint64_t start_lba;
    uint64_t length;
    size_t source_index;
};

class PrefillReader {
public:
    explicit PrefillReader(const SourceSpec& spec)
        : spec_(spec),
          input_(spec.prefill_path.c_str()),
          line_number_(0),
          records_(0),
          blocks_(0),
          have_previous_(false),
          previous_end_(0),
          finished_(false) {
        if (!input_) {
            throw std::runtime_error(
                "cannot open prefill sidecar: " + spec.prefill_path);
        }
        std::string header;
        if (!std::getline(input_, header)) {
            throw std::runtime_error("empty prefill sidecar: " + spec.prefill_path);
        }
        ++line_number_;
        if (header.compare(0, std::string(PREFILL_HEADER_PREFIX).size(),
                           PREFILL_HEADER_PREFIX) != 0) {
            throw std::runtime_error(
                "unsupported prefill sidecar header: " + spec.prefill_path);
        }
    }

    bool next(PrefillExtentRecord& output) {
        if (finished_) {
            return false;
        }
        std::string line;
        if (!std::getline(input_, line)) {
            finish();
            return false;
        }
        ++line_number_;
        if (line.empty()) {
            throw std::runtime_error(
                "blank prefill extent at " + spec_.prefill_path + ":" +
                std::to_string(line_number_));
        }
        size_t position = 0;
        require_json_char(line, position, '[');
        const std::string disk_id = parse_json_string(line, position);
        require_json_char(line, position, ',');
        const uint64_t start_lba = parse_json_u64(line, position);
        require_json_char(line, position, ',');
        const uint64_t length = parse_json_u64(line, position);
        require_json_char(line, position, ']');
        skip_json_space(line, position);
        if (position != line.size()) {
            throw std::runtime_error("trailing data in prefill extent");
        }
        if (!spec_.has_disk || disk_id != spec_.disk_id) {
            throw std::runtime_error(
                "prefill sidecar disk id does not match replay manifest");
        }
        if (length == 0 || start_lba >= LBA_LIMIT || length > LBA_LIMIT - start_lba) {
            throw std::runtime_error("prefill extent exceeds valid 40-bit LBA range");
        }
        if (have_previous_ && start_lba <= previous_end_) {
            throw std::runtime_error(
                "prefill extents must be sorted, non-overlapping and coalesced");
        }
        have_previous_ = true;
        previous_end_ = start_lba + length;
        ++records_;
        blocks_ = checked_add(blocks_, length, "prefill sidecar blocks");
        output.disk_num = spec_.numeric_disk_id;
        output.start_lba = start_lba;
        output.length = length;
        output.source_index = spec_.source_index;
        return true;
    }

private:
    const SourceSpec& spec_;
    std::ifstream input_;
    size_t line_number_;
    uint64_t records_;
    uint64_t blocks_;
    bool have_previous_;
    uint64_t previous_end_;
    bool finished_;

    void finish() {
        finished_ = true;
        if (records_ != spec_.extent_count || blocks_ != spec_.unique_vbas) {
            throw std::runtime_error(
                "prefill sidecar count does not match replay manifest: " +
                spec_.prefill_path);
        }
    }
};

struct PrefillGreater {
    bool operator()(
        const PrefillExtentRecord& left,
        const PrefillExtentRecord& right) const {
        if (left.disk_num != right.disk_num) {
            return left.disk_num > right.disk_num;
        }
        if (left.start_lba != right.start_lba) {
            return left.start_lba > right.start_lba;
        }
        return left.source_index > right.source_index;
    }
};

class PrefillMerger {
public:
    explicit PrefillMerger(const std::vector<SourceSpec>& specs) {
        readers_.reserve(specs.size());
        for (size_t index = 0; index < specs.size(); ++index) {
            readers_.push_back(
                std::unique_ptr<PrefillReader>(new PrefillReader(specs[index])));
            PrefillExtentRecord record;
            if (readers_.back()->next(record)) {
                heap_.push(record);
            }
        }
    }

    bool next(PrefillExtentRecord& output) {
        if (heap_.empty()) {
            return false;
        }
        PrefillExtentRecord current = pop_and_advance();
        uint64_t current_end = current.start_lba + current.length;
        while (!heap_.empty()) {
            const PrefillExtentRecord& candidate = heap_.top();
            if (
                candidate.disk_num != current.disk_num ||
                candidate.start_lba > current_end
            ) {
                break;
            }
            if (candidate.start_lba < current_end) {
                throw std::runtime_error(
                    "prefill sidecars overlap across selected segments");
            }
            const PrefillExtentRecord adjacent = pop_and_advance();
            current_end = checked_add(
                current_end, adjacent.length, "coalesced prefill extent");
        }
        current.length = current_end - current.start_lba;
        output = current;
        return true;
    }

private:
    std::vector<std::unique_ptr<PrefillReader> > readers_;
    std::priority_queue<
        PrefillExtentRecord,
        std::vector<PrefillExtentRecord>,
        PrefillGreater
    > heap_;

    PrefillExtentRecord pop_and_advance() {
        const PrefillExtentRecord current = heap_.top();
        heap_.pop();
        PrefillExtentRecord next_record;
        if (readers_[current.source_index]->next(next_record)) {
            heap_.push(next_record);
        }
        return current;
    }
};

}  // namespace

ReplayTiming::ReplayTiming()
    : total_ns(0),
      manifest_parse_ns(0),
      prefill_replay_ns(0),
      measurement_source_ns(0),
      feature_feed_ns(0),
      feature_finalize_ns(0),
      prefill_dispatch_ns(0),
      measurement_dispatch_ns(0),
      prefill_records(0),
      prefill_blocks(0),
      measurement_records(0),
      measurement_blocks(0) {}

ReplayResult run_replay(
    const std::string& manifest_path,
    Simulator& simulator) {
    const std::chrono::steady_clock::time_point total_started =
        std::chrono::steady_clock::now();
    ReplayResult result;

    const std::chrono::steady_clock::time_point manifest_started =
        std::chrono::steady_clock::now();
    const ReplayManifest manifest = read_manifest(manifest_path);
    result.timing.manifest_parse_ns = elapsed_nanoseconds(manifest_started);

    const std::chrono::steady_clock::time_point prefill_started =
        std::chrono::steady_clock::now();
    PrefillMerger prefill(manifest.sources);
    PrefillExtentRecord extent;
    uint64_t union_blocks = 0;
    while (prefill.next(extent)) {
        const std::chrono::steady_clock::time_point dispatch_started =
            std::chrono::steady_clock::now();
        simulator.process_prefill_batch(
            extent.disk_num, extent.start_lba, extent.length);
        result.timing.prefill_dispatch_ns += elapsed_nanoseconds(
            dispatch_started);
        ++result.timing.prefill_records;
        union_blocks = checked_add(
            union_blocks, extent.length, "replay prefill union blocks");
    }
    if (union_blocks != manifest.expected_wss) {
        throw std::runtime_error(
            "replay prefill union does not match manifest expected_wss");
    }
    result.timing.prefill_blocks = union_blocks;
    simulator.begin_measurement(manifest.expected_wss);
    result.timing.prefill_replay_ns = elapsed_nanoseconds(prefill_started);

    std::unique_ptr<wasp_features::MixedFeatureCollector> collector;
    if (manifest.emit_features) {
        wasp_features::MixedFeatureConfig feature_config;
        feature_config.time_start_us = manifest.time_start_us;
        feature_config.time_end_us = manifest.time_end_us;
        feature_config.window_seconds = manifest.window_seconds;
        feature_config.bit_quantiles = manifest.bit_quantiles;
        feature_config.expected_wss = manifest.expected_wss;
        collector.reset(new wasp_features::MixedFeatureCollector(feature_config));
    }
    const std::vector<wasp_trace::CanonicalTempSource> sources =
        wasp_features::make_canonical_temp_sources(
            measurement_feature_sources(manifest));
    wasp_trace::CanonicalTempMerger measurement(
        sources, manifest.time_start_us, manifest.time_end_us);
    std::vector<wasp_trace::CanonicalTempRecord> batch;
    batch.reserve(REPLAY_BATCH_RECORDS);
    bool exhausted = false;
    while (!exhausted) {
        batch.clear();
        const std::chrono::steady_clock::time_point source_started =
            std::chrono::steady_clock::now();
        while (batch.size() < REPLAY_BATCH_RECORDS) {
            wasp_trace::CanonicalTempRecord record;
            if (!measurement.next(record)) {
                exhausted = true;
                break;
            }
            batch.push_back(record);
        }
        result.timing.measurement_source_ns += elapsed_nanoseconds(
            source_started);
        if (batch.empty()) {
            continue;
        }
        if (collector.get() != NULL) {
            const std::chrono::steady_clock::time_point feature_started =
                std::chrono::steady_clock::now();
            for (size_t index = 0; index < batch.size(); ++index) {
                collector->feed(batch[index]);
            }
            result.timing.feature_feed_ns += elapsed_nanoseconds(feature_started);
        }
        const std::chrono::steady_clock::time_point dispatch_started =
            std::chrono::steady_clock::now();
        for (size_t index = 0; index < batch.size(); ++index) {
            const wasp_trace::CanonicalTempRecord& record = batch[index];
            simulator.process_measurement_batch(
                record.numeric_disk_id, record.lba, record.length);
            ++result.timing.measurement_records;
            result.timing.measurement_blocks = checked_add(
                result.timing.measurement_blocks,
                record.length,
                "replay measurement blocks");
        }
        result.timing.measurement_dispatch_ns += elapsed_nanoseconds(
            dispatch_started);
    }
    if (collector.get() != NULL) {
        const std::chrono::steady_clock::time_point finalize_started =
            std::chrono::steady_clock::now();
        result.mixed_features = collector->finish();
        result.timing.feature_finalize_ns = elapsed_nanoseconds(finalize_started);
        if (result.mixed_features.total_blocks != result.timing.measurement_blocks) {
            throw std::logic_error(
                "mixed features and simulator received different blocks");
        }
    }
    result.timing.total_ns = elapsed_nanoseconds(total_started);
    return result;
}

}  // namespace wasp

#include "GlobalTraceRouter.hpp"
#include "GlobalTrace.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace wasp_cluster {
namespace {

const char* const ROUTING_INPUT_SCHEMA = "# wasp-cluster-route-input-v1";
const char* const ADMISSIONS_SCHEMA = "# wasp-cluster-route-admissions-v1";
const char* const TEMPORAL_SCHEMA = "# wasp-cluster-route-temporal-v1";
const char* const BURST_SCHEMA = "# wasp-cluster-route-burst-v1";
const char* const EVENT_HEADER = "WASPSEV2";
const char* const BINARY_TRACE_MAGIC = "WASPGTB1";
const char* const BINARY_BURST_MAGIC = "WASPGBB1";
const std::size_t BINARY_TRACE_HEADER_BYTES = 32;
const std::size_t BINARY_TRACE_RECORD_BYTES = 32;
const std::size_t BINARY_BURST_RECORD_BYTES = 40;
const std::uint64_t SECTORS_PER_4K = 8;
const std::uint64_t CHUNK_SIZE_SECTORS = 2048;

std::uint64_t checked_add(
    std::uint64_t left,
    std::uint64_t right,
    const char* label) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left + right;
}

std::uint64_t read_u64_le(const unsigned char* bytes) {
    std::uint64_t value = 0;
    for (std::size_t index = 0; index < 8; ++index) {
        value |= static_cast<std::uint64_t>(bytes[index]) << (8 * index);
    }
    return value;
}

void write_u64_le(std::ostream& output, std::uint64_t value) {
    unsigned char bytes[8];
    for (std::size_t index = 0; index < 8; ++index) {
        bytes[index] = static_cast<unsigned char>(value >> (8 * index));
    }
    output.write(reinterpret_cast<const char*>(bytes), sizeof(bytes));
}

void write_binary_trace_header(
    std::ostream& output,
    std::uint64_t record_count) {
    output.write(BINARY_TRACE_MAGIC, 8);
    write_u64_le(output, BINARY_TRACE_RECORD_BYTES);
    write_u64_le(output, record_count);
    write_u64_le(output, 0);
}

void write_binary_burst_header(
    std::ostream& output,
    std::uint64_t record_count) {
    output.write(BINARY_BURST_MAGIC, 8);
    write_u64_le(output, BINARY_BURST_RECORD_BYTES);
    write_u64_le(output, record_count);
    write_u64_le(output, 0);
}

std::uint64_t read_binary_trace_header(std::istream& input) {
    unsigned char header[BINARY_TRACE_HEADER_BYTES];
    input.read(reinterpret_cast<char*>(header), sizeof(header));
    if (
        input.gcount() != static_cast<std::streamsize>(sizeof(header)) ||
        std::string(reinterpret_cast<const char*>(header), 8) !=
            BINARY_TRACE_MAGIC ||
        read_u64_le(header + 8) != BINARY_TRACE_RECORD_BYTES ||
        read_u64_le(header + 24) != 0
    ) {
        throw std::runtime_error("invalid global binary trace header");
    }
    return read_u64_le(header + 16);
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const std::size_t tab = line.find('\t', start);
        fields.push_back(line.substr(
            start,
            tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) {
            return fields;
        }
        start = tab + 1;
    }
}

std::uint64_t parse_u64(const std::string& text, const char* label) {
    return wasp_trace::parse_u64_span(text, 0, text.size(), label);
}

struct Device {
    std::uint64_t id;
    std::uint64_t capacity_blocks;
    std::uint64_t allocated_blocks;
};

struct Volume {
    std::uint64_t total_pages;
    std::uint64_t segment_count;
    std::vector<std::int64_t> assignments;
};

struct RoutingState {
    std::uint64_t segment_capacity_blocks;
    std::uint64_t admission_cursor;
    std::vector<Device> devices;
    std::unordered_map<std::uint64_t, std::size_t> device_index;
    std::unordered_map<std::uint64_t, Volume> volumes;
    // Offline controlled replays may copy one Segment's requests to several
    // independent SSDs. Keys are (compact Volume << 32 | Segment index); the
    // primary owner stays in Volume::assignments.
    std::unordered_map<std::uint64_t, std::vector<std::uint64_t> > replica_owners;
};

std::uint64_t segment_key(std::uint64_t compact_id, std::uint64_t segment_index) {
    if (compact_id > 0xffffffffULL || segment_index > 0xffffffffULL) {
        throw std::runtime_error("Segment key exceeds 32-bit fields");
    }
    return (compact_id << 32) | segment_index;
}

RoutingState load_routing_state(
    const std::string& path,
    bool allow_partial_assignments,
    bool allow_replicated_owners) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open routing input: " + path);
    }
    std::string line;
    if (!std::getline(input, line) || line != ROUTING_INPUT_SCHEMA) {
        throw std::runtime_error("invalid routing input header");
    }
    RoutingState state;
    state.segment_capacity_blocks = 0;
    state.admission_cursor = 0;
    bool have_parameters = false;
    std::vector<std::vector<std::string> > assignment_rows;
    std::uint64_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        const std::vector<std::string> fields = split_tabs(line);
        if (fields.empty()) {
            throw std::runtime_error("blank routing input row");
        }
        if (fields[0] == "P" && fields.size() == 3 && !have_parameters) {
            state.segment_capacity_blocks = parse_u64(
                fields[1], "segment_capacity_blocks");
            state.admission_cursor = parse_u64(fields[2], "admission_cursor");
            have_parameters = true;
        } else if (fields[0] == "D" && fields.size() == 4) {
            Device device;
            device.id = parse_u64(fields[1], "ssd_id");
            device.capacity_blocks = parse_u64(fields[2], "device_capacity");
            device.allocated_blocks = parse_u64(fields[3], "device_allocated");
            if (
                device.capacity_blocks == 0 ||
                device.allocated_blocks > device.capacity_blocks ||
                state.device_index.count(device.id) != 0
            ) {
                throw std::runtime_error("invalid or duplicate routing device");
            }
            state.device_index[device.id] = state.devices.size();
            state.devices.push_back(device);
        } else if (fields[0] == "V" && fields.size() == 4) {
            const std::uint64_t compact_id = parse_u64(
                fields[1], "compact_volume_id");
            Volume volume;
            volume.total_pages = parse_u64(fields[2], "total_pages");
            volume.segment_count = parse_u64(fields[3], "segment_count");
            if (
                volume.total_pages == 0 || volume.segment_count == 0 ||
                volume.segment_count > 0x100000000ULL ||
                state.volumes.count(compact_id) != 0 ||
                volume.segment_count > static_cast<std::uint64_t>(
                    std::numeric_limits<std::size_t>::max())
            ) {
                throw std::runtime_error("invalid or duplicate routing Volume");
            }
            volume.assignments.assign(
                static_cast<std::size_t>(volume.segment_count), -1);
            state.volumes[compact_id] = volume;
        } else if (fields[0] == "S" && fields.size() == 4) {
            assignment_rows.push_back(fields);
        } else {
            throw std::runtime_error(
                "invalid routing input row " + std::to_string(line_number));
        }
    }
    if (
        !input.eof() || !have_parameters ||
        state.segment_capacity_blocks == 0 || state.devices.empty() ||
        state.volumes.empty() || state.admission_cursor >= state.devices.size()
    ) {
        throw std::runtime_error("incomplete routing input");
    }
    std::vector<std::uint64_t> derived_load(state.devices.size(), 0);
    for (std::size_t row = 0; row < assignment_rows.size(); ++row) {
        const std::vector<std::string>& fields = assignment_rows[row];
        const std::uint64_t compact_id = parse_u64(
            fields[1], "compact_volume_id");
        const std::uint64_t segment_index = parse_u64(
            fields[2], "segment_index");
        const std::uint64_t ssd_id = parse_u64(fields[3], "ssd_id");
        std::unordered_map<std::uint64_t, Volume>::iterator volume =
            state.volumes.find(compact_id);
        const std::unordered_map<std::uint64_t, std::size_t>::const_iterator device =
            state.device_index.find(ssd_id);
        if (
            volume == state.volumes.end() ||
            segment_index >= volume->second.segment_count ||
            device == state.device_index.end()
        ) {
            throw std::runtime_error("invalid Segment assignment");
        }
        std::int64_t& primary =
            volume->second.assignments[static_cast<std::size_t>(segment_index)];
        if (primary < 0) {
            primary = static_cast<std::int64_t>(ssd_id);
        } else {
            std::vector<std::uint64_t>& replicas =
                state.replica_owners[segment_key(compact_id, segment_index)];
            if (
                !allow_replicated_owners ||
                static_cast<std::uint64_t>(primary) == ssd_id ||
                std::find(replicas.begin(), replicas.end(), ssd_id) != replicas.end()
            ) {
                throw std::runtime_error("duplicate Segment assignment");
            }
            replicas.push_back(ssd_id);
        }
        derived_load[device->second] = checked_add(
            derived_load[device->second],
            state.segment_capacity_blocks,
            "derived device load");
    }
    for (
        std::unordered_map<std::uint64_t, Volume>::const_iterator item =
            state.volumes.begin();
        item != state.volumes.end();
        ++item
    ) {
        const Volume& volume = item->second;
        const std::size_t assigned = static_cast<std::size_t>(std::count_if(
            volume.assignments.begin(),
            volume.assignments.end(),
            [](std::int64_t ssd_id) { return ssd_id >= 0; }));
        if (
            !allow_partial_assignments && assigned != 0 &&
            assigned != volume.assignments.size()
        ) {
            throw std::runtime_error("Volume has a partial Segment assignment");
        }
    }
    for (std::size_t index = 0; index < state.devices.size(); ++index) {
        if (derived_load[index] != state.devices[index].allocated_blocks) {
            throw std::runtime_error("routing device load does not match mapping");
        }
    }
    return state;
}

class EventWriter {
public:
    explicit EventWriter(const std::string& path, bool timed = false) : file_(NULL), buffer_(1 << 20) {
        file_ = std::fopen(path.c_str(), "wb");
        if (file_ == NULL) {
            throw std::runtime_error("cannot create SSD event file: " + path);
        }
        if (std::setvbuf(file_, &buffer_[0], _IOFBF, buffer_.size()) != 0) {
            std::fclose(file_);
            file_ = NULL;
            throw std::runtime_error("cannot configure SSD event buffer");
        }
        write_bytes(timed ? "WASPRUT1" : EVENT_HEADER, 8);
    }

    ~EventWriter() {
        if (file_ != NULL) {
            std::fclose(file_);
        }
    }

    void append(
        std::uint64_t compact_volume_id,
        std::uint64_t lba_4k,
        std::uint64_t length_4k) {
        if (compact_volume_id > std::numeric_limits<std::uint32_t>::max()) {
            throw std::runtime_error("SSD event disk_num exceeds uint32");
        }
        const unsigned char prefix[4] = {1, 0, 0, 0};
        write_bytes(reinterpret_cast<const char*>(prefix), sizeof(prefix));
        write_u32_le(static_cast<std::uint32_t>(compact_volume_id));
        write_u64_le(lba_4k);
        write_u64_le(length_4k);
    }

    void append_time(std::uint64_t timestamp, std::uint64_t volume,
                     std::uint64_t lba, std::uint64_t length) {
        write_u64_le(timestamp); write_u64_le(volume);
        write_u64_le(lba); write_u64_le(length);
    }

    void close() {
        if (file_ != NULL) {
            if (std::fclose(file_) != 0) {
                file_ = NULL;
                throw std::runtime_error("failed to close SSD event file");
            }
            file_ = NULL;
        }
    }

private:
    void write_bytes(const char* data, std::size_t size) {
        if (std::fwrite(data, 1, size, file_) != size) {
            throw std::runtime_error("failed to write SSD event file");
        }
    }

    void write_u32_le(std::uint32_t value) {
        unsigned char bytes[4];
        for (std::size_t index = 0; index < sizeof(bytes); ++index) {
            bytes[index] = static_cast<unsigned char>(value >> (8 * index));
        }
        write_bytes(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    }

    void write_u64_le(std::uint64_t value) {
        unsigned char bytes[8];
        for (std::size_t index = 0; index < sizeof(bytes); ++index) {
            bytes[index] = static_cast<unsigned char>(value >> (8 * index));
        }
        write_bytes(reinterpret_cast<const char*>(bytes), sizeof(bytes));
    }

    std::FILE* file_;
    std::vector<char> buffer_;
};

std::string event_path(const std::string& directory, std::uint64_t ssd_id) {
    std::ostringstream name;
    name << directory << "/ssd-" << std::setfill('0') << std::setw(4)
         << ssd_id << ".host.events";
    return name.str();
}

struct BucketAggregate {
    std::uint64_t requests;
    std::uint64_t blocks;

    BucketAggregate() : requests(0), blocks(0) {}
};

struct RouteStats {
    std::uint64_t scanned_records;
    std::uint64_t examined_records;
    std::uint64_t accepted_records;
    std::uint64_t dropped_records;
    std::uint64_t dropped_blocks;
    std::uint64_t host_blocks;
    std::uint64_t routed_event_records;
    std::uint64_t routed_host_blocks;
    std::uint64_t admitted_volumes;
    std::uint64_t admitted_segments;
    std::uint64_t temporal_rows;
    std::uint64_t burst_rows;
    bool have_last_timestamp;
    std::uint64_t last_timestamp_us;
    bool have_next_timestamp;
    std::uint64_t next_timestamp_us;
    std::set<std::uint64_t> dropped_volume_ids;
    std::vector<std::uint64_t> event_ssd_ids;

    RouteStats()
        : scanned_records(0), examined_records(0), accepted_records(0),
          dropped_records(0), dropped_blocks(0), host_blocks(0),
          routed_event_records(0), routed_host_blocks(0),
          admitted_volumes(0), admitted_segments(0), temporal_rows(0),
          burst_rows(0), have_last_timestamp(false), last_timestamp_us(0),
          have_next_timestamp(false), next_timestamp_us(0) {}
};

void write_json_u64_or_null(
    std::ostream& output,
    bool present,
    std::uint64_t value) {
    if (present) {
        output << value;
    } else {
        output << "null";
    }
}

void write_stats(
    const GlobalTraceRouterConfig& config,
    const RoutingState& state,
    const RouteStats& stats,
    double elapsed_seconds) {
    std::ofstream output(config.stats_output_path.c_str());
    if (!output) {
        throw std::runtime_error("cannot create native route stats");
    }
    output << "{\n"
           << "  \"schema\": \"wasp-cluster-native-route-v1\",\n"
           << "  \"start_timestamp_us\": " << config.start_timestamp_us << ",\n"
           << "  \"end_timestamp_us\": " << config.end_timestamp_us << ",\n"
           << "  \"source_format\": \""
           << (config.binary_trace_path.empty() ? "text_v1" : "binary_v1")
           << "\",\n"
           << "  \"source_byte_offset\": " << config.byte_offset << ",\n"
           << "  \"source_record_index\": " << config.record_index << ",\n"
           << "  \"source_records_scanned\": " << stats.scanned_records << ",\n"
           << "  \"examined_request_records\": " << stats.examined_records << ",\n"
           << "  \"request_records\": " << stats.accepted_records << ",\n"
           << "  \"dropped_out_of_capacity_request_records\": "
           << stats.dropped_records << ",\n"
           << "  \"dropped_out_of_capacity_host_write_blocks\": "
           << stats.dropped_blocks << ",\n"
           << "  \"host_write_blocks\": " << stats.host_blocks << ",\n"
           << "  \"routed_event_records\": " << stats.routed_event_records << ",\n"
           << "  \"routed_host_write_blocks\": " << stats.routed_host_blocks << ",\n"
           << "  \"arrived_volumes\": " << stats.admitted_volumes << ",\n"
           << "  \"admitted_segments\": " << stats.admitted_segments << ",\n"
           << "  \"next_admission_cursor\": " << state.admission_cursor << ",\n"
           << "  \"last_replayed_timestamp_us\": ";
    write_json_u64_or_null(
        output, stats.have_last_timestamp, stats.last_timestamp_us);
    output << ",\n  \"next_timestamp_us\": ";
    write_json_u64_or_null(
        output, stats.have_next_timestamp, stats.next_timestamp_us);
    output << ",\n  \"temporal_rows\": " << stats.temporal_rows
           << ",\n  \"burst_rows\": " << stats.burst_rows
           << ",\n  \"elapsed_seconds\": " << std::fixed
           << std::setprecision(6) << elapsed_seconds
           << ",\n  \"dropped_out_of_capacity_volume_ids\": [";
    for (
        std::set<std::uint64_t>::const_iterator item =
            stats.dropped_volume_ids.begin();
        item != stats.dropped_volume_ids.end();
        ++item
    ) {
        if (item != stats.dropped_volume_ids.begin()) {
            output << ", ";
        }
        output << *item;
    }
    output << "],\n  \"event_ssd_ids\": [";
    for (std::size_t index = 0; index < stats.event_ssd_ids.size(); ++index) {
        if (index != 0) {
            output << ", ";
        }
        output << stats.event_ssd_ids[index];
    }
    output << "]\n}\n";
    if (!output) {
        throw std::runtime_error("failed to write native route stats");
    }
}

}  // namespace

GlobalTraceRouterConfig::GlobalTraceRouterConfig()
    : byte_offset(0), record_index(0), start_timestamp_us(0), end_timestamp_us(0),
      bucket_us(0), progress_every_records(10000000), emit_events(true), emit_timestamps(false),
      emit_burst(false), drop_unassigned(false), allow_replicated_owners(false),
      prepare_binary_cache(false) {}

void prepare_global_trace_binary_cache(const GlobalTraceRouterConfig& config) {
    const RoutingState state = load_routing_state(
        config.routing_input_path, false, false);
    std::ifstream input(config.trace_path.c_str(), std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open global trace: " + config.trace_path);
    }
    std::string line;
    if (!std::getline(input, line) || line != wasp_trace::GLOBAL_TRACE_HEADER) {
        throw std::runtime_error("invalid global trace header");
    }
    std::ofstream output(config.binary_trace_path.c_str(),
                         std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "cannot create global binary trace: " + config.binary_trace_path);
    }
    write_binary_trace_header(output, 0);
    std::ofstream burst_output(config.binary_burst_path.c_str(),
                               std::ios::binary | std::ios::trunc);
    if (!burst_output) {
        throw std::runtime_error(
            "cannot create global binary burst cache: " +
            config.binary_burst_path);
    }
    write_binary_burst_header(burst_output, 0);
    std::uint64_t records = 0;
    std::uint64_t burst_records = 0;
    std::unordered_map<std::uint64_t, BucketAggregate> segment_bucket;
    bool have_bucket = false;
    std::uint64_t current_bucket = 0;
    const auto flush_burst_bucket = [&]() {
        if (!have_bucket) {
            return;
        }
        std::vector<std::pair<std::uint64_t, BucketAggregate> > ordered(
            segment_bucket.begin(), segment_bucket.end());
        std::sort(ordered.begin(), ordered.end(),
            [](const std::pair<std::uint64_t, BucketAggregate>& left,
               const std::pair<std::uint64_t, BucketAggregate>& right) {
                return left.first < right.first;
            });
        const std::uint64_t bucket_start = current_bucket * config.bucket_us;
        for (std::size_t index = 0; index < ordered.size(); ++index) {
            write_u64_le(burst_output, bucket_start);
            write_u64_le(burst_output, ordered[index].first >> 32);
            write_u64_le(
                burst_output, ordered[index].first & 0xffffffffULL);
            write_u64_le(burst_output, ordered[index].second.requests);
            write_u64_le(burst_output, ordered[index].second.blocks);
            ++burst_records;
        }
        segment_bucket.clear();
    };
    bool have_previous = false;
    std::uint64_t previous_timestamp = 0;
    std::uint64_t previous_compact = 0;
    const std::chrono::steady_clock::time_point started =
        std::chrono::steady_clock::now();
    while (std::getline(input, line)) {
        wasp_trace::GlobalTraceRecord record;
        try {
            record = wasp_trace::parse_global_trace_record(line);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "invalid global trace record near cache record " +
                std::to_string(records + 1) + ": " + error.what());
        }
        if (
            record.length_sectors == 0 ||
            (have_previous &&
             (record.timestamp_us < previous_timestamp ||
              (record.timestamp_us == previous_timestamp &&
               record.compact_volume_id < previous_compact)))
        ) {
            throw std::runtime_error("global trace ordering or extent is invalid");
        }
        previous_timestamp = record.timestamp_us;
        previous_compact = record.compact_volume_id;
        have_previous = true;
        write_u64_le(output, record.timestamp_us);
        write_u64_le(output, record.compact_volume_id);
        write_u64_le(output, record.lba_sectors);
        write_u64_le(output, record.length_sectors);
        const std::unordered_map<std::uint64_t, Volume>::const_iterator volume_item =
            state.volumes.find(record.compact_volume_id);
        if (volume_item == state.volumes.end()) {
            throw std::runtime_error("global trace references unknown Volume");
        }
        const Volume& volume = volume_item->second;
        const std::uint64_t final_sector = checked_add(
            record.lba_sectors,
            record.length_sectors - 1,
            "global trace extent");
        const std::uint64_t first_page = record.lba_sectors / SECTORS_PER_4K;
        const std::uint64_t final_page = final_sector / SECTORS_PER_4K;
        if (final_page < volume.total_pages) {
            if (
                record.lba_sectors / CHUNK_SIZE_SECTORS !=
                final_sector / CHUNK_SIZE_SECTORS
            ) {
                throw std::runtime_error(
                    "global trace request crosses a 1 MiB chunk");
            }
            const std::uint64_t bucket = record.timestamp_us / config.bucket_us;
            if (!have_bucket || bucket != current_bucket) {
                flush_burst_bucket();
                current_bucket = bucket;
                have_bucket = true;
            }
            const std::uint64_t segment_index =
                (record.lba_sectors / CHUNK_SIZE_SECTORS) %
                volume.segment_count;
            if (record.compact_volume_id > 0xffffffffULL) {
                throw std::runtime_error(
                    "compact Volume id exceeds burst key width");
            }
            const std::uint64_t key =
                (record.compact_volume_id << 32) | segment_index;
            BucketAggregate& aggregate = segment_bucket[key];
            aggregate.requests = checked_add(
                aggregate.requests, 1, "burst cache requests");
            aggregate.blocks = checked_add(
                aggregate.blocks,
                final_page - first_page + 1,
                "burst cache blocks");
        }
        ++records;
        if (
            config.progress_every_records != 0 &&
            records % config.progress_every_records == 0
        ) {
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            std::cerr << "[cluster-trace-cache] records=" << records
                      << " elapsed=" << std::fixed << std::setprecision(1)
                      << elapsed << "s rate=" << std::setprecision(0)
                      << (elapsed > 0.0 ? records / elapsed : 0.0)
                      << " records/s\n";
        }
    }
    if (!input.eof()) {
        throw std::runtime_error("failed while reading global trace");
    }
    flush_burst_bucket();
    output.seekp(0);
    write_binary_trace_header(output, records);
    burst_output.seekp(0);
    write_binary_burst_header(burst_output, burst_records);
    output.close();
    burst_output.close();
    if (!output || !burst_output) {
        throw std::runtime_error("failed to close global binary cache");
    }
    std::cerr << "[cluster-trace-cache] complete records=" << records
              << " burst_rows=" << burst_records << "\n";
}

void route_global_trace_epoch(const GlobalTraceRouterConfig& config) {
    if (config.allow_replicated_owners && !config.drop_unassigned) {
        throw std::runtime_error(
            "replicated Segment owners require --drop-unassigned 1");
    }
    RoutingState state = load_routing_state(
        config.routing_input_path,
        config.drop_unassigned,
        config.allow_replicated_owners);
    std::ofstream admissions(config.admissions_output_path.c_str());
    std::ofstream temporal(config.temporal_output_path.c_str());
    std::ofstream burst;
    if (!admissions || !temporal) {
        throw std::runtime_error("cannot create native route sidecar");
    }
    admissions << ADMISSIONS_SCHEMA << "\n"
               << "compact_volume_id\tsegment_index\tssd_id\n";
    temporal << TEMPORAL_SCHEMA << "\n"
             << "bucket_start_us\tssd_id\thost_write_blocks\n";
    if (config.emit_burst) {
        burst.open(config.burst_output_path.c_str());
        if (!burst) {
            throw std::runtime_error("cannot create native burst sidecar");
        }
        burst << BURST_SCHEMA << "\n"
              << "bucket_start_us\tcompact_volume_id\tsegment_index\t"
              << "host_requests\thost_write_blocks\n";
    }

    const bool binary_input = !config.binary_trace_path.empty();
    std::ifstream input(
        (binary_input ? config.binary_trace_path : config.trace_path).c_str(),
        std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open global trace input");
    }
    std::string line;
    std::uint64_t binary_record_count = 0;
    if (binary_input) {
        binary_record_count = read_binary_trace_header(input);
        if (config.record_index > binary_record_count) {
            throw std::runtime_error("native route record index is invalid");
        }
        if (config.record_index >
            (std::numeric_limits<std::uint64_t>::max() -
             BINARY_TRACE_HEADER_BYTES) / BINARY_TRACE_RECORD_BYTES) {
            throw std::runtime_error("native route record offset overflows");
        }
        const std::uint64_t offset = checked_add(
            BINARY_TRACE_HEADER_BYTES,
            config.record_index * BINARY_TRACE_RECORD_BYTES,
            "binary trace offset");
        input.seekg(static_cast<std::streamoff>(offset));
    } else {
        if (!std::getline(input, line) || line != wasp_trace::GLOBAL_TRACE_HEADER) {
            throw std::runtime_error("invalid global trace header");
        }
        const std::streamoff first_record_offset = input.tellg();
        if (
            config.byte_offset < static_cast<std::uint64_t>(first_record_offset) ||
            config.byte_offset > static_cast<std::uint64_t>(
                std::numeric_limits<std::streamoff>::max())
        ) {
            throw std::runtime_error("native route byte offset is invalid");
        }
        input.clear();
        input.seekg(static_cast<std::streamoff>(config.byte_offset));
    }
    if (!input) {
        throw std::runtime_error("cannot seek global trace");
    }

    RouteStats stats;
    std::map<std::uint64_t, std::unique_ptr<EventWriter> > event_writers;
    std::map<std::uint64_t, std::unique_ptr<EventWriter> > time_writers;
    std::unordered_map<std::uint64_t, BucketAggregate> segment_bucket;
    std::vector<std::uint64_t> ssd_bucket(state.devices.size(), 0);
    bool have_bucket = false;
    std::uint64_t current_bucket = 0;
    bool have_previous = false;
    std::uint64_t previous_timestamp = 0;
    std::uint64_t previous_compact = 0;
    const std::chrono::steady_clock::time_point started =
        std::chrono::steady_clock::now();

    const auto flush_bucket = [&]() {
        if (!have_bucket) {
            return;
        }
        const std::uint64_t bucket_start = current_bucket * config.bucket_us;
        for (std::size_t index = 0; index < ssd_bucket.size(); ++index) {
            if (ssd_bucket[index] != 0) {
                temporal << bucket_start << '\t' << state.devices[index].id
                         << '\t' << ssd_bucket[index] << '\n';
                ++stats.temporal_rows;
            }
        }
        if (config.emit_burst) {
            std::vector<std::pair<std::uint64_t, BucketAggregate> > ordered(
                segment_bucket.begin(), segment_bucket.end());
            std::sort(ordered.begin(), ordered.end(),
                [](const std::pair<std::uint64_t, BucketAggregate>& left,
                   const std::pair<std::uint64_t, BucketAggregate>& right) {
                    return left.first < right.first;
                });
            for (std::size_t index = 0; index < ordered.size(); ++index) {
                const std::uint64_t compact_id = ordered[index].first >> 32;
                const std::uint64_t segment_index =
                    ordered[index].first & 0xffffffffULL;
                burst << bucket_start << '\t' << compact_id << '\t'
                      << segment_index << '\t'
                      << ordered[index].second.requests << '\t'
                      << ordered[index].second.blocks << '\n';
                ++stats.burst_rows;
            }
        }
        std::fill(ssd_bucket.begin(), ssd_bucket.end(), 0);
        segment_bucket.clear();
    };

    while (true) {
        wasp_trace::GlobalTraceRecord record;
        if (binary_input) {
            unsigned char bytes[BINARY_TRACE_RECORD_BYTES];
            input.read(reinterpret_cast<char*>(bytes), sizeof(bytes));
            if (input.gcount() == 0 && input.eof()) {
                break;
            }
            if (input.gcount() != static_cast<std::streamsize>(sizeof(bytes))) {
                throw std::runtime_error("truncated global binary trace record");
            }
            record.timestamp_us = read_u64_le(bytes);
            record.compact_volume_id = read_u64_le(bytes + 8);
            record.lba_sectors = read_u64_le(bytes + 16);
            record.length_sectors = read_u64_le(bytes + 24);
        } else {
            if (!std::getline(input, line)) {
                break;
            }
            try {
                record = wasp_trace::parse_global_trace_record(line);
            } catch (const std::exception& error) {
                throw std::runtime_error(
                    "invalid global trace record near routed record " +
                    std::to_string(stats.scanned_records + 1) + ": " + error.what());
            }
        }
        ++stats.scanned_records;
        if (
            record.length_sectors == 0 ||
            (have_previous &&
             (record.timestamp_us < previous_timestamp ||
              (record.timestamp_us == previous_timestamp &&
               record.compact_volume_id < previous_compact)))
        ) {
            throw std::runtime_error("global trace ordering or extent is invalid");
        }
        previous_timestamp = record.timestamp_us;
        previous_compact = record.compact_volume_id;
        have_previous = true;
        if (record.timestamp_us < config.start_timestamp_us) {
            continue;
        }
        if (record.timestamp_us >= config.end_timestamp_us) {
            stats.have_next_timestamp = true;
            stats.next_timestamp_us = record.timestamp_us;
            break;
        }
        ++stats.examined_records;
        std::unordered_map<std::uint64_t, Volume>::iterator volume_item =
            state.volumes.find(record.compact_volume_id);
        if (volume_item == state.volumes.end()) {
            throw std::runtime_error("global trace references unknown Volume");
        }
        Volume& volume = volume_item->second;
        const std::uint64_t final_sector = checked_add(
            record.lba_sectors,
            record.length_sectors - 1,
            "global trace extent");
        const std::uint64_t first_page = record.lba_sectors / SECTORS_PER_4K;
        const std::uint64_t final_page = final_sector / SECTORS_PER_4K;
        const std::uint64_t length_4k = final_page - first_page + 1;
        if (final_page >= volume.total_pages) {
            ++stats.dropped_records;
            stats.dropped_blocks = checked_add(
                stats.dropped_blocks, length_4k, "dropped host blocks");
            stats.dropped_volume_ids.insert(record.compact_volume_id);
            continue;
        }
        if (
            record.lba_sectors / CHUNK_SIZE_SECTORS !=
            final_sector / CHUNK_SIZE_SECTORS
        ) {
            throw std::runtime_error("global trace request crosses a 1 MiB chunk");
        }
        const std::uint64_t segment_index =
            (record.lba_sectors / CHUNK_SIZE_SECTORS) % volume.segment_count;
        if (volume.assignments[static_cast<std::size_t>(segment_index)] < 0) {
            if (config.drop_unassigned) {
                continue;
            }
            for (
                std::uint64_t index = 0;
                index < volume.segment_count;
                ++index
            ) {
                const std::size_t start = static_cast<std::size_t>(
                    state.admission_cursor % state.devices.size());
                bool placed = false;
                for (
                    std::size_t offset = 0;
                    offset < state.devices.size();
                    ++offset
                ) {
                    const std::size_t candidate =
                        (start + offset) % state.devices.size();
                    Device& device = state.devices[candidate];
                    if (
                        device.allocated_blocks <= device.capacity_blocks &&
                        state.segment_capacity_blocks <=
                            device.capacity_blocks - device.allocated_blocks
                    ) {
                        device.allocated_blocks = checked_add(
                            device.allocated_blocks,
                            state.segment_capacity_blocks,
                            "admission device load");
                        volume.assignments[static_cast<std::size_t>(index)] =
                            static_cast<std::int64_t>(device.id);
                        state.admission_cursor =
                            (candidate + 1) % state.devices.size();
                        admissions << record.compact_volume_id << '\t' << index
                                   << '\t' << device.id << '\n';
                        ++stats.admitted_segments;
                        placed = true;
                        break;
                    }
                }
                if (!placed) {
                    throw std::runtime_error(
                        "no feasible SSD for native Round-Robin admission");
                }
            }
            ++stats.admitted_volumes;
        }
        const std::uint64_t primary_ssd = static_cast<std::uint64_t>(
            volume.assignments[static_cast<std::size_t>(segment_index)]);
        const std::vector<std::uint64_t>* replicas = NULL;
        if (!state.replica_owners.empty()) {
            const std::unordered_map<std::uint64_t, std::vector<std::uint64_t> >::const_iterator
                replica_item = state.replica_owners.find(
                    segment_key(record.compact_volume_id, segment_index));
            if (replica_item != state.replica_owners.end()) {
                replicas = &replica_item->second;
            }
        }
        const std::uint64_t bucket = record.timestamp_us / config.bucket_us;
        if (!have_bucket || bucket != current_bucket) {
            flush_bucket();
            current_bucket = bucket;
            have_bucket = true;
        }
        const std::size_t owner_count = 1 + (replicas == NULL ? 0 : replicas->size());
        for (std::size_t owner = 0; owner < owner_count; ++owner) {
            const std::uint64_t ssd_id =
                owner == 0 ? primary_ssd : (*replicas)[owner - 1];
            const std::unordered_map<std::uint64_t, std::size_t>::const_iterator
                device_item = state.device_index.find(ssd_id);
            if (device_item == state.device_index.end()) {
                throw std::runtime_error("routed Segment references unknown SSD");
            }
            if (config.emit_events) {
                std::unique_ptr<EventWriter>& writer = event_writers[ssd_id];
                if (!writer) {
                    writer.reset(new EventWriter(
                        event_path(config.output_directory, ssd_id)));
                }
                writer->append(record.compact_volume_id, first_page, length_4k);
            }
            if (config.emit_timestamps) {
                std::unique_ptr<EventWriter>& writer = time_writers[ssd_id];
                if (!writer) writer.reset(new EventWriter(
                    event_path(config.output_directory, ssd_id) + ".time", true));
                writer->append_time(record.timestamp_us, record.compact_volume_id,
                                    first_page, length_4k);
            }
            ssd_bucket[device_item->second] = checked_add(
                ssd_bucket[device_item->second], length_4k, "SSD bucket blocks");
            ++stats.routed_event_records;
            stats.routed_host_blocks = checked_add(
                stats.routed_host_blocks, length_4k, "routed host write blocks");
        }
        if (config.emit_burst) {
            if (record.compact_volume_id > 0xffffffffULL) {
                throw std::runtime_error("compact Volume id exceeds burst key width");
            }
            const std::uint64_t key =
                (record.compact_volume_id << 32) | segment_index;
            BucketAggregate& aggregate = segment_bucket[key];
            aggregate.requests = checked_add(
                aggregate.requests, 1, "burst bucket requests");
            aggregate.blocks = checked_add(
                aggregate.blocks, length_4k, "burst bucket blocks");
        }
        ++stats.accepted_records;
        stats.host_blocks = checked_add(
            stats.host_blocks, length_4k, "host write blocks");
        stats.have_last_timestamp = true;
        stats.last_timestamp_us = record.timestamp_us;

        if (
            config.progress_every_records != 0 &&
            stats.examined_records % config.progress_every_records == 0
        ) {
            const double elapsed = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started).count();
            const double rate = elapsed > 0.0
                ? static_cast<double>(stats.examined_records) / elapsed
                : 0.0;
            std::cerr << "[cluster-route-native] examined="
                      << stats.examined_records << " accepted="
                      << stats.accepted_records << " elapsed=" << std::fixed
                      << std::setprecision(1) << elapsed << "s rate="
                      << std::setprecision(0) << rate << " records/s\n";
        }
    }
    if (!input.eof() && !stats.have_next_timestamp) {
        throw std::runtime_error("failed while reading global trace");
    }
    flush_bucket();
    for (
        std::map<std::uint64_t, std::unique_ptr<EventWriter> >::iterator item =
            event_writers.begin();
        item != event_writers.end();
        ++item
    ) {
        item->second->close();
        stats.event_ssd_ids.push_back(item->first);
    }
    for (auto& item : time_writers) item.second->close();
    admissions.close();
    temporal.close();
    if (config.emit_burst) {
        burst.close();
    }
    if (!admissions || !temporal || (config.emit_burst && !burst)) {
        throw std::runtime_error("failed to close native route sidecar");
    }
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - started).count();
    write_stats(config, state, stats, elapsed);
    std::cerr << "[cluster-route-native] complete examined="
              << stats.examined_records << " accepted=" << stats.accepted_records
              << " host_pages=" << stats.host_blocks << " elapsed="
              << std::fixed << std::setprecision(1) << elapsed << "s\n";
}

}  // namespace wasp_cluster

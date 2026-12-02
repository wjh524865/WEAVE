#include "SegmentEventSpool.hpp"
#include "../../trace/cpp/GlobalTrace.hpp"

namespace wasp_features {
uint64_t checked_add(uint64_t left, uint64_t right, const char* label) {
    if (right > std::numeric_limits<uint64_t>::max() - left) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left + right;
}

uint64_t checked_mul(uint64_t left, uint64_t right, const char* label) {
    if (left != 0 && right > std::numeric_limits<uint64_t>::max() / left) {
        throw std::overflow_error(std::string(label) + " overflows uint64");
    }
    return left * right;
}

uint64_t parse_u64(const std::string& text, const std::string& label) {
    if (text.empty()) {
        throw std::runtime_error(label + " is empty");
    }
    uint64_t value = 0;
    for (size_t index = 0; index < text.size(); ++index) {
        const char ch = text[index];
        if (ch < '0' || ch > '9') {
            throw std::runtime_error(label + " is not an unsigned integer");
        }
        const uint64_t digit = static_cast<uint64_t>(ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) {
            throw std::runtime_error(label + " overflows uint64");
        }
        value = value * 10ULL + digit;
    }
    return value;
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t tab = line.find('\t', start);
        fields.push_back(line.substr(
            start,
            tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) {
            return fields;
        }
        start = tab + 1;
    }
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
    throw std::runtime_error("catalog contains invalid hexadecimal text");
}

std::string decode_hex(const std::string& encoded) {
    if (encoded.size() % 2 != 0) {
        throw std::runtime_error("catalog hexadecimal text has odd length");
    }
    std::string decoded;
    decoded.reserve(encoded.size() / 2);
    for (size_t index = 0; index < encoded.size(); index += 2) {
        decoded.push_back(static_cast<char>(
            (hex_nibble(encoded[index]) << 4) |
            hex_nibble(encoded[index + 1])));
    }
    return decoded;
}

std::string padded_index(uint64_t value, size_t width) {
    std::ostringstream output;
    output << std::setw(static_cast<int>(width)) << std::setfill('0') << value;
    return output.str();
}

std::string join_path(const std::string& root, const std::string& name) {
    if (root.empty()) {
        return name;
    }
    const char final = root[root.size() - 1];
    return root + (final == '/' ? "" : "/") + name;
}

bool file_exists(const std::string& path) {
    std::ifstream input(path.c_str(), std::ios::binary);
    return static_cast<bool>(input);
}

uint64_t file_size(const std::string& path) {
    std::ifstream input(path.c_str(), std::ios::binary | std::ios::ate);
    if (!input) {
        return 0;
    }
    const std::streamoff value = input.tellg();
    if (value < 0) {
        throw std::runtime_error("cannot determine file size: " + path);
    }
    return static_cast<uint64_t>(value);
}

Catalog read_catalog(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open UID profile catalog: " + path);
    }
    std::string line;
    if (!std::getline(input, line) || line != CATALOG_SCHEMA) {
        throw std::runtime_error("unsupported UID profile catalog: " + path);
    }
    if (!std::getline(input, line) || line !=
        "compact_volume_id\tvolume_id_hex\tsegment_count\ttotal_pages") {
        throw std::runtime_error("invalid UID profile catalog columns");
    }
    Catalog catalog;
    uint64_t previous_compact = 0;
    bool have_previous = false;
    uint64_t next_ordinal = 0;
    size_t line_number = 2;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty()) {
            throw std::runtime_error(
                "blank UID profile catalog row " + std::to_string(line_number));
        }
        const std::vector<std::string> fields = split_tabs(line);
        if (fields.size() != 4) {
            throw std::runtime_error(
                "invalid UID profile catalog row " + std::to_string(line_number));
        }
        VolumeLayout layout;
        layout.compact_id = parse_u64(fields[0], "compact_volume_id");
        layout.volume_id = decode_hex(fields[1]);
        layout.segment_count = parse_u64(fields[2], "segment_count");
        layout.total_pages = parse_u64(fields[3], "total_pages");
        layout.base_ordinal = next_ordinal;
        if (
            layout.volume_id.empty() || layout.segment_count == 0 ||
            layout.total_pages == 0 ||
            (have_previous && layout.compact_id <= previous_compact)
        ) {
            throw std::runtime_error("invalid or unordered UID profile catalog");
        }
        if (layout.segment_count > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("Volume segment_count exceeds uint32");
        }
        next_ordinal = checked_add(
            next_ordinal,
            layout.segment_count,
            "Segment ordinal");
        if (next_ordinal > std::numeric_limits<uint32_t>::max()) {
            throw std::runtime_error("global Segment catalog exceeds uint32");
        }
        for (uint64_t index = 0; index < layout.segment_count; ++index) {
            const uint64_t pages_per_chunk = CHUNK_SIZE_SECTORS / SECTORS_PER_4K;
            const uint64_t total_chunks =
                (layout.total_pages + pages_per_chunk - 1) / pages_per_chunk;
            if (index >= total_chunks) {
                throw std::runtime_error(
                    "Volume has more Segments than addressable chunks");
            }
            const uint64_t local_chunks =
                (total_chunks - 1 - index) / layout.segment_count + 1;
            catalog.segments.push_back(SegmentIdentity{
                layout.volume_id + "/seg_" + padded_index(index, 3),
                checked_mul(
                    local_chunks,
                    pages_per_chunk,
                    "Segment local page capacity"),
            });
        }
        catalog.by_compact_id.insert(std::make_pair(layout.compact_id, layout));
        previous_compact = layout.compact_id;
        have_previous = true;
    }
    if (catalog.segments.empty()) {
        throw std::runtime_error("UID profile catalog contains no Segments");
    }
    return catalog;
}

static_assert(
    sizeof(SpoolRecord) == SPOOL_RECORD_BYTES,
    "SpoolRecord must remain a compact 32-byte in-memory value");

void encode_spool_record(const SpoolRecord& record, char* output) {
    // Preserve the original native-endian on-disk field order. The in-memory
    // member order is different only to remove compiler padding.
    std::memcpy(output, &record.timestamp_us, sizeof(record.timestamp_us));
    std::memcpy(
        output + 8,
        &record.segment_ordinal,
        sizeof(record.segment_ordinal));
    std::memcpy(output + 12, &record.lba_4k, sizeof(record.lba_4k));
    std::memcpy(output + 20, &record.length_4k, sizeof(record.length_4k));
    std::memcpy(
        output + 24,
        &record.global_page_offset,
        sizeof(record.global_page_offset));
}

void decode_spool_record(const char* input, SpoolRecord& record) {
    std::memcpy(&record.timestamp_us, input, sizeof(record.timestamp_us));
    std::memcpy(
        &record.segment_ordinal,
        input + 8,
        sizeof(record.segment_ordinal));
    std::memcpy(&record.lba_4k, input + 12, sizeof(record.lba_4k));
    std::memcpy(&record.length_4k, input + 20, sizeof(record.length_4k));
    std::memcpy(
        &record.global_page_offset,
        input + 24,
        sizeof(record.global_page_offset));
}

std::string spool_path(const SegmentSpoolConfig& config, size_t partition) {
    return join_path(
        config.spool_dir,
        "uid-part-" + padded_index(partition, 6) + ".bin");
}

bool enable_persistent_spool_writers(
    uint64_t required_descriptors,
    uint64_t& effective_soft_limit) {
#if WASP_UID_HAS_RLIMIT
    struct rlimit limits;
    if (getrlimit(RLIMIT_NOFILE, &limits) != 0) {
        effective_soft_limit = 0;
        return false;
    }
    if (limits.rlim_cur != RLIM_INFINITY) {
        effective_soft_limit = static_cast<uint64_t>(limits.rlim_cur);
    } else {
        effective_soft_limit = std::numeric_limits<uint64_t>::max();
    }
    if (
        limits.rlim_cur != RLIM_INFINITY &&
        effective_soft_limit < required_descriptors &&
        required_descriptors <= static_cast<uint64_t>(
            std::numeric_limits<rlim_t>::max()) &&
        (limits.rlim_max == RLIM_INFINITY ||
         required_descriptors <= static_cast<uint64_t>(limits.rlim_max))
    ) {
        struct rlimit raised = limits;
        raised.rlim_cur = static_cast<rlim_t>(required_descriptors);
        if (setrlimit(RLIMIT_NOFILE, &raised) == 0) {
            limits = raised;
            effective_soft_limit = required_descriptors;
        }
    }
    return limits.rlim_cur == RLIM_INFINITY ||
        effective_soft_limit >= required_descriptors;
#else
    static_cast<void>(required_descriptors);
    effective_soft_limit = 0;
    return false;
#endif
}

class PartitionSpoolWriters {
public:
    PartitionSpoolWriters(
        const SegmentSpoolConfig& config,
        SpoolStats& stats)
        : config_(config),
          stats_(stats),
          persistent_(false),
          closed_(false),
          outputs_(static_cast<size_t>(config.partition_count)),
          scratch_(checked_mul(
              SPOOL_IO_RECORDS,
              SPOOL_RECORD_BYTES,
              "spool I/O buffer bytes")) {
        const uint64_t required = checked_add(
            config.partition_count,
            SPOOL_FD_RESERVE,
            "persistent spool file descriptors");
        uint64_t soft_limit = 0;
        persistent_ = enable_persistent_spool_writers(required, soft_limit);
        std::cerr << "[uid-profile-native] spool_writer_mode="
                  << (persistent_ ? "persistent" : "reopen-fallback")
                  << " required_fds=" << required
                  << " effective_soft_limit=" << soft_limit << "\n";
    }

    void write_batch(
        size_t partition,
        const std::vector<SpoolRecord>& records) {
        if (closed_) {
            throw std::runtime_error("UID spool writer is already closed");
        }
        if (records.empty()) {
            return;
        }
        if (partition >= outputs_.size()) {
            throw std::runtime_error("UID spool partition is out of range");
        }
        if (persistent_) {
            if (!outputs_[partition]) {
                const std::string path = spool_path(config_, partition);
                errno = 0;
                outputs_[partition].reset(new std::ofstream(
                    path.c_str(),
                    std::ios::binary | std::ios::out | std::ios::trunc));
                if (!*outputs_[partition]) {
                    const int open_error = errno;
                    outputs_[partition].reset();
                    if (open_error == EMFILE || open_error == ENFILE) {
                        switch_to_reopen_fallback(open_error);
                        write_reopen_batch(partition, records);
                        return;
                    }
                    throw std::runtime_error(
                        "cannot open UID spool output: " + path);
                }
                stats_.created[partition] = true;
            }
            write_encoded(*outputs_[partition], records);
            return;
        }
        write_reopen_batch(partition, records);
    }

    void close_all() {
        if (closed_) {
            return;
        }
        for (size_t partition = 0; partition < outputs_.size(); ++partition) {
            if (!outputs_[partition]) {
                continue;
            }
            outputs_[partition]->flush();
            outputs_[partition]->close();
            if (!*outputs_[partition]) {
                throw std::runtime_error(
                    "cannot finalize UID spool output: " +
                    spool_path(config_, partition));
            }
        }
        closed_ = true;
    }

private:
    void close_persistent_outputs() {
        for (size_t partition = 0; partition < outputs_.size(); ++partition) {
            if (!outputs_[partition]) {
                continue;
            }
            outputs_[partition]->flush();
            outputs_[partition]->close();
            if (!*outputs_[partition]) {
                throw std::runtime_error(
                    "cannot finalize UID spool output: " +
                    spool_path(config_, partition));
            }
            outputs_[partition].reset();
        }
    }

    void switch_to_reopen_fallback(int open_error) {
        close_persistent_outputs();
        persistent_ = false;
        std::cerr
            << "[uid-profile-native] spool_writer_mode=reopen-fallback"
            << " reason=" << (open_error == EMFILE ? "EMFILE" : "ENFILE")
            << "\n";
    }

    void write_reopen_batch(
        size_t partition,
        const std::vector<SpoolRecord>& records) {
        const std::string path = spool_path(config_, partition);
        const std::ios::openmode mode =
            std::ios::binary | std::ios::out |
            (stats_.created[partition] ? std::ios::app : std::ios::trunc);
        std::ofstream output(path.c_str(), mode);
        if (!output) {
            throw std::runtime_error("cannot open UID spool output: " + path);
        }
        write_encoded(output, records);
        output.close();
        if (!output) {
            throw std::runtime_error("cannot finalize UID spool output: " + path);
        }
        stats_.created[partition] = true;
    }

    void write_encoded(
        std::ostream& output,
        const std::vector<SpoolRecord>& records) {
        size_t begin = 0;
        while (begin < records.size()) {
            const size_t count = std::min(
                SPOOL_IO_RECORDS,
                records.size() - begin);
            for (size_t index = 0; index < count; ++index) {
                encode_spool_record(
                    records[begin + index],
                    &scratch_[index * SPOOL_RECORD_BYTES]);
            }
            const size_t bytes = count * SPOOL_RECORD_BYTES;
            output.write(
                &scratch_[0],
                static_cast<std::streamsize>(bytes));
            if (!output) {
                throw std::runtime_error("cannot write UID spool records");
            }
            begin += count;
        }
    }

    const SegmentSpoolConfig& config_;
    SpoolStats& stats_;
    bool persistent_;
    bool closed_;
    std::vector<std::unique_ptr<std::ofstream> > outputs_;
    std::vector<char> scratch_;
};

void flush_spool_buffers(
    std::vector<std::vector<SpoolRecord> >& buffers,
    PartitionSpoolWriters& writers) {
    for (size_t partition = 0; partition < buffers.size(); ++partition) {
        std::vector<SpoolRecord>& records = buffers[partition];
        if (records.empty()) {
            continue;
        }
        writers.write_batch(partition, records);
        std::vector<SpoolRecord>().swap(records);
    }
}

SpoolStats spool_global_trace(
    const SegmentSpoolConfig& config,
    const Catalog& catalog) {
    std::ifstream input(config.trace_path.c_str(), std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open global trace: " + config.trace_path);
    }
    std::string line;
    if (!std::getline(input, line) || line != wasp_trace::GLOBAL_TRACE_HEADER) {
        throw std::runtime_error("invalid global trace header");
    }
    std::vector<std::vector<SpoolRecord> > buffers(
        static_cast<size_t>(config.partition_count));
    SpoolStats stats(static_cast<size_t>(config.partition_count));
    PartitionSpoolWriters writers(config, stats);
    uint64_t buffered = 0;
    int64_t previous_timestamp = 0;
    uint64_t previous_compact = 0;
    bool have_previous = false;
    uint64_t line_number = 1;
    const std::chrono::steady_clock::time_point started =
        std::chrono::steady_clock::now();

    while (std::getline(input, line)) {
        ++line_number;
        wasp_trace::GlobalTraceRecord raw;
        try {
            raw = wasp_trace::parse_global_trace_record(line);
        } catch (const std::exception& error) {
            throw std::runtime_error(
                "invalid global trace record at line " +
                std::to_string(line_number) + ": " + error.what());
        }
        const uint64_t raw_timestamp = raw.timestamp_us;
        const uint64_t compact_id = raw.compact_volume_id;
        const uint64_t lba = raw.lba_sectors;
        const uint64_t length = raw.length_sectors;
        if (
            raw_timestamp > static_cast<uint64_t>(
                std::numeric_limits<int64_t>::max()) ||
            length == 0
        ) {
            throw std::runtime_error("global trace record is out of range");
        }
        const int64_t timestamp = static_cast<int64_t>(raw_timestamp);
        if (!stats.have_source_timestamp) {
            stats.source_first_timestamp_us = raw_timestamp;
            stats.have_source_timestamp = true;
        }
        if (
            have_previous &&
            (timestamp < previous_timestamp ||
             (timestamp == previous_timestamp && compact_id < previous_compact))
        ) {
            throw std::runtime_error("global trace ordering regressed");
        }
        previous_timestamp = timestamp;
        previous_compact = compact_id;
        have_previous = true;
        if (timestamp < config.analysis_start_us) {
            continue;
        }
        if (timestamp >= config.analysis_end_us) {
            stats.end_boundary_timestamp_us = raw_timestamp;
            stats.reached_analysis_end = true;
            break;
        }
        const std::unordered_map<uint64_t, VolumeLayout>::const_iterator found =
            catalog.by_compact_id.find(compact_id);
        if (found == catalog.by_compact_id.end()) {
            throw std::runtime_error("global trace references unknown Volume");
        }
        const VolumeLayout& volume = found->second;
        const uint64_t final_sector = checked_add(lba, length - 1, "trace extent");
        if (lba / CHUNK_SIZE_SECTORS != final_sector / CHUNK_SIZE_SECTORS) {
            throw std::runtime_error("global trace request crosses a 1 MiB chunk");
        }
        const uint64_t first_page = lba / SECTORS_PER_4K;
        const uint64_t final_page = final_sector / SECTORS_PER_4K;
        if (final_page >= volume.total_pages) {
            stats.skipped_capacity_exceeded_records = checked_add(
                stats.skipped_capacity_exceeded_records,
                1,
                "capacity-exceeded skipped records");
            stats.skipped_capacity_exceeded_pages = checked_add(
                stats.skipped_capacity_exceeded_pages,
                final_page - first_page + 1,
                "capacity-exceeded skipped touched pages");
            continue;
        }
        const uint64_t segment_index =
            (lba / CHUNK_SIZE_SECTORS) % volume.segment_count;
        const uint64_t chunk_index = lba / CHUNK_SIZE_SECTORS;
        const uint64_t ordinal64 = checked_add(
            volume.base_ordinal,
            segment_index,
            "Segment ordinal");
        const uint64_t length_4k = final_page - first_page + 1;
        if (
            ordinal64 > std::numeric_limits<uint32_t>::max() ||
            length_4k > std::numeric_limits<uint32_t>::max()
        ) {
            throw std::runtime_error("routed write exceeds spool field width");
        }
        const uint32_t ordinal = static_cast<uint32_t>(ordinal64);
        const uint64_t local_first_page = checked_add(
            checked_mul(
                chunk_index / volume.segment_count,
                CHUNK_SIZE_SECTORS / SECTORS_PER_4K,
                "Segment local chunk offset"),
            first_page % (CHUNK_SIZE_SECTORS / SECTORS_PER_4K),
            "Segment local page");
        if (
            checked_add(local_first_page, length_4k, "Segment local extent") >
            catalog.segments[ordinal].local_capacity_pages
        ) {
            throw std::runtime_error("routed write exceeds Segment capacity");
        }
        const size_t partition = static_cast<size_t>(
            ordinal64 % config.partition_count);
        buffers[partition].push_back(SpoolRecord(
            timestamp,
            ordinal,
            local_first_page,
            static_cast<uint32_t>(length_4k),
            stats.pages));
        ++buffered;
        ++stats.records;
        stats.pages = checked_add(stats.pages, length_4k, "touched pages");
        if (!stats.have_timestamp) {
            stats.first_timestamp_us = raw_timestamp;
            stats.have_timestamp = true;
        }
        stats.last_timestamp_us = raw_timestamp;
        if (
            config.progress_every_records != 0 &&
            stats.records % config.progress_every_records == 0
        ) {
            const double elapsed = std::chrono::duration_cast<
                std::chrono::duration<double> >(
                    std::chrono::steady_clock::now() - started).count();
            std::cerr << "[uid-profile-native] spool records=" << stats.records
                      << " pages=" << stats.pages
                      << " elapsed_seconds=" << elapsed << "\n";
        }
        if (buffered >= config.buffer_records) {
            flush_spool_buffers(buffers, writers);
            buffered = 0;
        }
    }
    if (!stats.reached_analysis_end && !config.allow_covered_eof) {
        throw std::runtime_error(
            "global trace ended before the configured analysis end");
    }
    flush_spool_buffers(buffers, writers);
    writers.close_all();
    return stats;
}


}  // namespace wasp_features


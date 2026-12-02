#pragma once
// Shared exact extent routing/spooling for UID and retention timeline collectors.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#define WASP_UID_HAS_RLIMIT 1
#else
#define WASP_UID_HAS_RLIMIT 0
#endif


namespace wasp_features {
const char* const CATALOG_SCHEMA = "# wasp-uid-profile-catalog-v1";
const uint64_t SECTORS_PER_4K = 8;
const uint64_t CHUNK_SIZE_SECTORS = 2048;
const size_t SPOOL_RECORD_BYTES = 32;
const size_t SPOOL_IO_RECORDS = 65536;
const uint64_t SPOOL_FD_RESERVE = 128;

struct SegmentSpoolConfig {
    std::string trace_path, catalog_path, spool_dir;
    int64_t analysis_start_us = 0, analysis_end_us = 0;
    uint64_t partition_count = 0, buffer_records = 0, progress_every_records = 0;
    // A derived trace can prove a half-open time range in its manifest even
    // when filtering removes every record near the right boundary.
    bool allow_covered_eof = false;
};
struct VolumeLayout {
    uint64_t compact_id;
    std::string volume_id;
    uint64_t segment_count;
    uint64_t total_pages;
    uint64_t base_ordinal;
};

struct SegmentIdentity {
    std::string stable_id;
    uint64_t local_capacity_pages;
};

struct Catalog {
    std::unordered_map<uint64_t, VolumeLayout> by_compact_id;
    std::vector<SegmentIdentity> segments;
};

struct SpoolRecord {
    int64_t timestamp_us;
    uint64_t lba_4k;
    // Zero-based cluster host-page prefix before this accepted extent.  It is
    // a placement-independent progress coordinate; GC/migration never enter
    // this trace spool.
    uint64_t global_page_offset;
    uint32_t segment_ordinal;
    uint32_t length_4k;

    SpoolRecord()
        : timestamp_us(0),
          lba_4k(0),
          global_page_offset(0),
          segment_ordinal(0),
          length_4k(0) {}

    SpoolRecord(
        int64_t timestamp,
        uint32_t ordinal,
        uint64_t lba,
        uint32_t length,
        uint64_t page_offset)
        : timestamp_us(timestamp),
          lba_4k(lba),
          global_page_offset(page_offset),
          segment_ordinal(ordinal),
          length_4k(length) {}
};

struct Event {
    int64_t timestamp_us;
    uint64_t lba_4k;
    uint32_t length_4k;
};

struct SegmentEvents {
    std::vector<Event> events;
    uint64_t page_events;

    SegmentEvents() : page_events(0) {}
};

struct SpoolStats {
    uint64_t records;
    uint64_t pages;
    uint64_t source_first_timestamp_us;
    uint64_t end_boundary_timestamp_us;
    uint64_t first_timestamp_us;
    uint64_t last_timestamp_us;
    uint64_t skipped_capacity_exceeded_records;
    uint64_t skipped_capacity_exceeded_pages;
    bool have_source_timestamp;
    bool reached_analysis_end;
    bool have_timestamp;
    std::vector<bool> created;

    explicit SpoolStats(size_t partitions)
        : records(0),
          pages(0),
          source_first_timestamp_us(0),
          end_boundary_timestamp_us(0),
          first_timestamp_us(0),
          last_timestamp_us(0),
          skipped_capacity_exceeded_records(0),
          skipped_capacity_exceeded_pages(0),
          have_source_timestamp(false),
          reached_analysis_end(false),
          have_timestamp(false),
          created(partitions, false) {}
};

uint64_t checked_add(uint64_t, uint64_t, const char*);
uint64_t checked_mul(uint64_t, uint64_t, const char*);
uint64_t parse_u64(const std::string&, const std::string&);
std::vector<std::string> split_tabs(const std::string&);
std::string padded_index(uint64_t, size_t);
std::string join_path(const std::string&, const std::string&);
bool file_exists(const std::string&);
uint64_t file_size(const std::string&);
Catalog read_catalog(const std::string&);
void decode_spool_record(const char*, SpoolRecord&);
std::string spool_path(const SegmentSpoolConfig&, size_t);
SpoolStats spool_global_trace(const SegmentSpoolConfig&, const Catalog&);
class BufferedSpoolReader {
public:
    explicit BufferedSpoolReader(const std::string& path)
        : input_(path.c_str(), std::ios::binary),
          path_(path),
          buffer_(checked_mul(
              SPOOL_IO_RECORDS,
              SPOOL_RECORD_BYTES,
              "spool read buffer bytes")),
          position_(0),
          available_(0) {
        if (!input_) {
            throw std::runtime_error("cannot open UID spool input: " + path_);
        }
    }

    bool next(SpoolRecord& record) {
        if (position_ == available_ && !refill()) {
            return false;
        }
        decode_spool_record(&buffer_[position_], record);
        position_ += SPOOL_RECORD_BYTES;
        return true;
    }

private:
    bool refill() {
        if (input_.bad()) {
            throw std::runtime_error("cannot read UID spool input: " + path_);
        }
        if (input_.eof()) {
            return false;
        }
        input_.read(
            &buffer_[0],
            static_cast<std::streamsize>(buffer_.size()));
        const std::streamsize count = input_.gcount();
        if (
            input_.bad() ||
            (!input_ && !input_.eof())
        ) {
            throw std::runtime_error("cannot read UID spool input: " + path_);
        }
        if (count == 0) {
            if (input_.eof()) {
                return false;
            }
            throw std::runtime_error("cannot read UID spool input: " + path_);
        }
        if (
            count < 0 ||
            static_cast<size_t>(count) % SPOOL_RECORD_BYTES != 0
        ) {
            throw std::runtime_error("truncated UID profile spool record");
        }
        position_ = 0;
        available_ = static_cast<size_t>(count);
        return true;
    }

    std::ifstream input_;
    std::string path_;
    std::vector<char> buffer_;
    size_t position_;
    size_t available_;
};


}  // namespace wasp_features


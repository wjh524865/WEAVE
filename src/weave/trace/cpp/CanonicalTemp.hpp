#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wasp_trace {

const uint64_t CANONICAL_LBA_BITS = 40;
const uint64_t CANONICAL_LBA_LIMIT = 1ULL << CANONICAL_LBA_BITS;
// Reserve the all-ones 24-bit prefix so UINT64_MAX remains an empty-key sentinel.
const uint64_t MAX_CANONICAL_DISK_ID =
    (1ULL << (64 - CANONICAL_LBA_BITS)) - 2;

uint64_t parse_decimal_u64(
    const std::string& text,
    const std::string& label);
std::vector<std::string> split_tab_fields(const std::string& line);
std::string decode_hex_text(const std::string& encoded);
int64_t parse_trace_timestamp_us(
    const std::string& text,
    const std::string& label);

struct CanonicalTempSource {
    // Consumer-defined stable cross-source order after timestamp/sequence/fragment.
    size_t merge_rank;
    bool has_disk;
    uint64_t numeric_disk_id;
    std::string disk_id;
    std::string temp_path;
};

struct CanonicalTempRecord {
    int64_t timestamp_us;
    uint64_t numeric_disk_id;
    uint64_t lba;
    uint64_t length;
    uint64_t source_sequence;
    uint64_t fragment_index;
    size_t source_index;
    size_t merge_rank;
    const std::string* disk_id;
};

class CanonicalTempMerger {
public:
    CanonicalTempMerger(
        const std::vector<CanonicalTempSource>& sources,
        int64_t time_start_us,
        int64_t time_end_us);
    ~CanonicalTempMerger();

    bool next(CanonicalTempRecord& output);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;

    CanonicalTempMerger(const CanonicalTempMerger&);
    CanonicalTempMerger& operator=(const CanonicalTempMerger&);
};

}  // namespace wasp_trace

#include "Simulator.hpp"
#include "CheckpointFormat.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace wasp {

namespace {

const char LIVE_PAGES_HEADER[] =
    "# wasp-live-pages-v2 block_size_bytes=4096 "
    "record_bytes=16 encoding=native_u64_vba_length";
const char LIVE_COUNTS_LAYOUT_SCHEMA[] = "# wasp-live-count-layout-v1";
const char LIVE_COUNTS_SCHEMA[] =
    "# wasp-live-counts-v1 block_size_bytes=4096";
const uint64_t PLACEMENT_CHUNK_BLOCKS = 256;
const std::size_t METADATA_IO_BUFFER_BYTES = 8 * 1024 * 1024;

struct BasicCheckpointRecord {
    uint64_t key;
    uint64_t pba;
};

struct SepBITCheckpointRecord {
    uint64_t key;
    uint64_t pba;
    uint64_t last_user_write_timestamp;
};

struct MinosCheckpointRecord {
    uint64_t key;
    uint64_t pba;
    uint32_t group;
    uint32_t gc_count;
    uint32_t category;
    uint32_t flags;
    uint32_t frequency_epoch;
    uint8_t frequency_bits;
    uint8_t reserved_policy;
    uint8_t reserved[2];
    uint64_t first_ingress;
    uint64_t last_ingress;
};

static_assert(sizeof(BasicCheckpointRecord) == checkpoint_format::BASIC_METADATA_RECORD_BYTES,
              "checkpoint-v2 basic record size changed");
static_assert(sizeof(SepBITCheckpointRecord) == checkpoint_format::SEPBIT_METADATA_RECORD_BYTES,
              "checkpoint-v2 SepBIT record size changed");
static_assert(sizeof(MinosCheckpointRecord) == checkpoint_format::MINOS_METADATA_RECORD_BYTES,
              "checkpoint-v3 MINOS record size changed");

template <typename Record>
class BufferedRecordWriter {
public:
    explicit BufferedRecordWriter(std::ostream& output)
        : output_(output), records_() {
        records_.reserve(std::max<std::size_t>(
            1, METADATA_IO_BUFFER_BYTES / sizeof(Record)));
    }

    void append(const Record& record) {
        records_.push_back(record);
        if (records_.size() == records_.capacity()) {
            flush();
        }
    }

    void flush() {
        if (records_.empty()) {
            return;
        }
        output_.write(
            reinterpret_cast<const char*>(&records_[0]),
            static_cast<std::streamsize>(records_.size() * sizeof(Record)));
        if (!output_) {
            throw std::runtime_error("failed to write SSD checkpoint metadata");
        }
        records_.clear();
    }

private:
    std::ostream& output_;
    std::vector<Record> records_;
};

template <typename Record, typename Visitor>
void read_metadata_records(
    std::istream& input,
    uint64_t count,
    Visitor visitor) {
    const std::size_t records_per_buffer = std::max<std::size_t>(
        1, METADATA_IO_BUFFER_BYTES / sizeof(Record));
    std::vector<Record> records(records_per_buffer);
    uint64_t remaining = count;
    while (remaining > 0) {
        const std::size_t current = static_cast<std::size_t>(
            std::min<uint64_t>(remaining, records_per_buffer));
        input.read(
            reinterpret_cast<char*>(&records[0]),
            static_cast<std::streamsize>(current * sizeof(Record)));
        if (!input) {
            throw std::runtime_error("truncated SSD checkpoint metadata");
        }
        for (std::size_t index = 0; index < current; ++index) {
            visitor(records[index]);
        }
        remaining -= current;
    }
}

struct LiveCountTable {
    std::vector<std::vector<uint64_t> > counts;
    std::vector<uint8_t> present;
    uint64_t total;

    LiveCountTable() : counts(), present(), total(0) {}

    void account(uint64_t key) {
        const uint64_t disk_num = key >> LBA_BITS;
        if (disk_num >= counts.size() || !present[static_cast<std::size_t>(disk_num)]) {
            throw std::runtime_error(
                "live metadata references a Volume absent from count layout");
        }
        std::vector<uint64_t>& volume_counts =
            counts[static_cast<std::size_t>(disk_num)];
        const uint64_t lba = key & (LBA_LIMIT - 1);
        const std::size_t segment_index = static_cast<std::size_t>(
            (lba / PLACEMENT_CHUNK_BLOCKS) % volume_counts.size());
        if (volume_counts[segment_index] ==
            std::numeric_limits<uint64_t>::max()) {
            throw std::runtime_error("live-page count overflow");
        }
        ++volume_counts[segment_index];
        ++total;
    }
};

LiveCountTable load_live_count_layout(const std::string& layout_path) {
    std::ifstream layout(layout_path.c_str());
    if (!layout) {
        throw std::runtime_error(
            "cannot open live-count layout: " + layout_path);
    }
    std::string line;
    if (!std::getline(layout, line) || line != LIVE_COUNTS_LAYOUT_SCHEMA) {
        throw std::runtime_error("invalid live-count layout schema");
    }
    if (!std::getline(layout, line) || line != "compact_volume_id\tsegment_count") {
        throw std::runtime_error("invalid live-count layout columns");
    }
    LiveCountTable result;
    uint64_t previous_disk = std::numeric_limits<uint64_t>::max();
    while (std::getline(layout, line)) {
        std::istringstream row(line);
        uint64_t disk_num = 0;
        uint64_t segment_count = 0;
        char separator = '\0';
        if (!(row >> disk_num) ||
            !row.get(separator) ||
            separator != '\t' ||
            !(row >> segment_count) ||
            row.peek() != std::char_traits<char>::eof() ||
            disk_num > MAX_DISK_NUM ||
            segment_count == 0 ||
            segment_count > std::numeric_limits<uint32_t>::max() ||
            (previous_disk != std::numeric_limits<uint64_t>::max() && disk_num <= previous_disk)) {
            throw std::runtime_error("invalid live-count layout row");
        }
        if (disk_num >= result.counts.size()) {
            result.counts.resize(static_cast<std::size_t>(disk_num + 1));
            result.present.resize(static_cast<std::size_t>(disk_num + 1), 0);
        }
        result.counts[static_cast<std::size_t>(disk_num)].assign(
            static_cast<std::size_t>(segment_count), 0);
        result.present[static_cast<std::size_t>(disk_num)] = 1;
        previous_disk = disk_num;
    }
    if (result.counts.empty()) {
        throw std::runtime_error("live-count layout contains no Volumes");
    }
    return result;
}

void write_live_count_output(
    const LiveCountTable& table,
    const std::string& output_path,
    uint64_t expected_total) {
    std::ofstream output(output_path.c_str(), std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "cannot create live-count output: " + output_path);
    }
    output << LIVE_COUNTS_SCHEMA << "\n"
           << "compact_volume_id\tsegment_index\tlive_pages\n";
    for (std::size_t disk_num = 0; disk_num < table.counts.size(); ++disk_num) {
        if (!table.present[disk_num]) {
            continue;
        }
        for (
            std::size_t segment_index = 0;
            segment_index < table.counts[disk_num].size();
            ++segment_index
        ) {
            const uint64_t value = table.counts[disk_num][segment_index];
            if (value != 0) {
                output << disk_num << '\t' << segment_index << '\t'
                       << value << '\n';
            }
        }
    }
    if (!output || table.total != expected_total) {
        throw std::runtime_error("live-count output violates page conservation");
    }
}

template <typename T>
void write_value(std::ostream& output, const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("failed to write SSD checkpoint");
    }
}

template <typename T>
T read_value(std::istream& input) {
    T value;
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("truncated SSD checkpoint");
    }
    return value;
}

void write_bool(std::ostream& output, bool value) {
    write_value<uint8_t>(output, value ? 1 : 0);
}

bool read_bool(std::istream& input) {
    const uint8_t value = read_value<uint8_t>(input);
    if (value > 1) {
        throw std::runtime_error("invalid boolean in SSD checkpoint");
    }
    return value == 1;
}

template <typename T>
void write_vector(std::ostream& output, const std::vector<T>& values) {
    write_value<uint64_t>(output, static_cast<uint64_t>(values.size()));
    for (size_t index = 0; index < values.size(); ++index) {
        write_value<T>(output, values[index]);
    }
}

template <typename T>
std::vector<T> read_vector(std::istream& input, uint64_t maximum) {
    const uint64_t count = read_value<uint64_t>(input);
    if (count > maximum || count > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("SSD checkpoint vector exceeds expected size");
    }
    std::vector<T> values;
    values.reserve(static_cast<size_t>(count));
    for (uint64_t index = 0; index < count; ++index) {
        values.push_back(read_value<T>(input));
    }
    return values;
}

void write_segment(std::ostream& output, const SegmentMeta& segment) {
    write_value<uint32_t>(output, segment.used_blocks);
    write_value<uint32_t>(output, segment.valid_blocks);
    write_value<uint32_t>(output, segment.invalid_blocks);
    write_value<uint32_t>(output, segment.sealed_position);
    write_value<uint32_t>(output, segment.dirty_position);
    write_value<uint32_t>(output, segment.open_slot);
    write_value<uint64_t>(output, segment.seal_timestamp);
    write_value<uint64_t>(output, segment.creation_timestamp);
    write_value<uint8_t>(output, static_cast<uint8_t>(segment.state));
    write_value<uint8_t>(output, segment.class_id);
}

SegmentMeta read_segment(std::istream& input) {
    SegmentMeta segment;
    segment.used_blocks = read_value<uint32_t>(input);
    segment.valid_blocks = read_value<uint32_t>(input);
    segment.invalid_blocks = read_value<uint32_t>(input);
    segment.sealed_position = read_value<uint32_t>(input);
    segment.dirty_position = read_value<uint32_t>(input);
    segment.open_slot = read_value<uint32_t>(input);
    segment.seal_timestamp = read_value<uint64_t>(input);
    segment.creation_timestamp = read_value<uint64_t>(input);
    const uint8_t raw_state = read_value<uint8_t>(input);
    if (raw_state > static_cast<uint8_t>(SegmentState::SEALED)) {
        throw std::runtime_error("invalid segment state in SSD checkpoint");
    }
    segment.state = static_cast<SegmentState>(raw_state);
    segment.class_id = read_value<uint8_t>(input);
    return segment;
}

void write_adaptive_segment(
    std::ostream& output,
    const SegmentMeta& segment,
    uint64_t policy_unit_stamp) {
    write_segment(output, segment);
    write_value<uint64_t>(output, policy_unit_stamp);
}

SegmentMeta read_adaptive_segment(
    std::istream& input,
    uint64_t* policy_unit_stamp) {
    if (policy_unit_stamp == NULL) {
        throw std::invalid_argument("adaptive segment seal output is null");
    }
    SegmentMeta segment = read_segment(input);
    *policy_unit_stamp = read_value<uint64_t>(input);
    return segment;
}

void require_equal(uint64_t actual, uint64_t expected, const char* label) {
    if (actual != expected) {
        throw std::runtime_error(
            std::string("SSD checkpoint ") + label + " mismatch");
    }
}

template <typename KeyAt>
void write_live_page_extents_by_key(
    const std::string& path,
    size_t entry_count,
    KeyAt key_at) {
    if (path.empty()) {
        return;
    }
    std::ofstream output(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot create live-page index: " + path);
    }
    output << LIVE_PAGES_HEADER << "\n";
    size_t index = 0;
    while (index < entry_count) {
        const uint64_t first = key_at(index);
        const uint64_t disk_num = first >> LBA_BITS;
        uint64_t length = 1;
        while (
            index + length < entry_count &&
            key_at(index + static_cast<size_t>(length)) == first + length &&
            (key_at(index + static_cast<size_t>(length)) >> LBA_BITS) == disk_num) {
            ++length;
        }
        write_value<uint64_t>(output, first);
        write_value<uint64_t>(output, length);
        index += static_cast<size_t>(length);
    }
    if (!output) {
        throw std::runtime_error("failed to write live-page index: " + path);
    }
}

template <typename Entry>
void write_live_page_extents(
    const std::string& path,
    const std::vector<Entry>& entries) {
    write_live_page_extents_by_key(
        path, entries.size(),
        [&](size_t index) { return entries[index].first; });
}

void write_live_page_extents(
    const std::string& path,
    const std::vector<uint64_t>& keys) {
    write_live_page_extents_by_key(
        path, keys.size(),
        [&](size_t index) { return keys[index]; });
}

}  // namespace

void Simulator::save_checkpoint(
    const std::string& path,
    const std::string& live_pages_path,
    const std::string& live_counts_layout_path,
    const std::string& live_counts_output_path) const {
    if (live_counts_layout_path.empty() != live_counts_output_path.empty()) {
        throw std::invalid_argument(
            "live-count layout and output must be supplied together");
    }
    if (in_gc_ || pending_rewrite_vba_ != INVALID_VBA) {
        throw std::logic_error("cannot checkpoint an in-flight SSD operation");
    }
    check_invariants(config_.check_invariants);
    std::ofstream output(path.c_str(), std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("cannot create SSD checkpoint: " + path);
    }
    const char* checkpoint_magic = adaptive_policy()
        ? checkpoint_format::v3_magic()
        : checkpoint_format::v2_magic();
    const uint32_t magic_size =
        static_cast<uint32_t>(std::strlen(checkpoint_magic));
    write_value<uint32_t>(output, magic_size);
    output.write(checkpoint_magic, magic_size);

    write_value<uint32_t>(output, static_cast<uint32_t>(config_.placement));
    write_value<uint32_t>(output, static_cast<uint32_t>(config_.gc));
    write_value<uint32_t>(output, config_.segment_size);
    write_value<uint32_t>(output, open_stream_count_);
    write_value<uint64_t>(output, config_.ssd_capacity);
    write_value<uint64_t>(output, gc_trigger_segments_);

    write_value<uint64_t>(output, static_cast<uint64_t>(segments_.size()));
    for (size_t index = 0; index < segments_.size(); ++index) {
        if (adaptive_policy()) {
            write_adaptive_segment(
                output, segments_[index], adaptive_unit_stamp_[index]);
        } else {
            write_segment(output, segments_[index]);
        }
    }
    write_vector<uint32_t>(output, free_segment_ids_);
    write_vector<uint32_t>(output, sealed_segment_ids_);
    write_vector<uint32_t>(output, dirty_segment_ids_);
    write_vector<uint32_t>(output, open_segment_ids_);

    std::unique_ptr<LiveCountTable> live_counts;
    if (!live_counts_layout_path.empty()) {
        live_counts.reset(new LiveCountTable(
            load_live_count_layout(live_counts_layout_path)));
    }

    if (config_.placement == PlacementKind::SEPBIT) {
        if (live_pages_path.empty()) {
            write_value<uint64_t>(
                output, static_cast<uint64_t>(sepbit_metadata_.size()));
            BufferedRecordWriter<SepBITCheckpointRecord> writer(output);
            sepbit_metadata_.for_each(
                [&](uint64_t key, const SepBITBlockInfo& value) {
                    SepBITCheckpointRecord record;
                    record.key = key;
                    record.pba = value.pba;
                    record.last_user_write_timestamp =
                        value.last_user_write_timestamp;
                    writer.append(record);
                    if (live_counts) {
                        live_counts->account(key);
                    }
                });
            writer.flush();
        } else {
            std::vector<uint64_t> keys;
            keys.reserve(sepbit_metadata_.size());
            sepbit_metadata_.for_each(
                [&](uint64_t key, const SepBITBlockInfo&) {
                    keys.push_back(key);
                    if (live_counts) {
                        live_counts->account(key);
                    }
                });
            std::sort(keys.begin(), keys.end());
            write_value<uint64_t>(
                output, static_cast<uint64_t>(keys.size()));
            BufferedRecordWriter<SepBITCheckpointRecord> writer(output);
            for (size_t index = 0; index < keys.size(); ++index) {
                const SepBITBlockInfo* info = sepbit_metadata_.find(keys[index]);
                if (info == NULL) {
                    throw std::logic_error(
                        "SepBIT metadata changed during checkpoint save");
                }
                SepBITCheckpointRecord record;
                record.key = keys[index];
                record.pba = info->pba;
                record.last_user_write_timestamp =
                    info->last_user_write_timestamp;
                writer.append(record);
            }
            writer.flush();
            write_live_page_extents(live_pages_path, keys);
        }
    } else if (config_.placement == PlacementKind::MINOS) {
        // Checkpoint records remain canonically ordered by VBA, but copying
        // every 48-byte adaptive value solely for sorting creates a second
        // multi-GiB page-state image.  Sort only exact keys and look the stable
        // values up while streaming records.
        std::vector<uint64_t> keys;
        keys.reserve(adaptive_metadata_.size());
        adaptive_metadata_.for_each(
            [&](uint64_t key, const AdaptiveBlockInfo&) {
                keys.push_back(key);
                if (live_counts) {
                    live_counts->account(key);
                }
            });
        std::sort(keys.begin(), keys.end());
        write_value<uint64_t>(output, static_cast<uint64_t>(keys.size()));
        {
            BufferedRecordWriter<MinosCheckpointRecord> writer(output);
            for (size_t index = 0; index < keys.size(); ++index) {
                const AdaptiveBlockInfo* info = adaptive_metadata_.find(keys[index]);
                if (info == NULL) {
                    throw std::logic_error(
                        "adaptive metadata changed during checkpoint save");
                }
                const ssd_policy::AdaptivePageState& state = info->policy_state;
                MinosCheckpointRecord record = MinosCheckpointRecord();
                record.key = keys[index];
                record.pba = info->pba;
                record.group = state.group;
                record.gc_count = state.gc_count;
                record.category = state.category;
                record.flags = state.flags;
                record.frequency_epoch = state.frequency_epoch;
                record.frequency_bits = state.frequency_bits;
                record.reserved_policy = 0;
                record.first_ingress = state.first_ingress;
                record.last_ingress = state.last_ingress;
                writer.append(record);
            }
            writer.flush();
        }
        if (!live_pages_path.empty()) {
            write_live_page_extents(live_pages_path, keys);
        }
    } else {
        if (live_pages_path.empty()) {
            write_value<uint64_t>(
                output, static_cast<uint64_t>(basic_metadata_.size()));
            BufferedRecordWriter<BasicCheckpointRecord> writer(output);
            basic_metadata_.for_each(
                [&](uint64_t key, const BasicBlockInfo& value) {
                    BasicCheckpointRecord record;
                    record.key = key;
                    record.pba = value.pba;
                    writer.append(record);
                    if (live_counts) {
                        live_counts->account(key);
                    }
                });
            writer.flush();
        } else {
            std::vector<uint64_t> keys;
            keys.reserve(basic_metadata_.size());
            basic_metadata_.for_each(
                [&](uint64_t key, const BasicBlockInfo&) {
                    keys.push_back(key);
                    if (live_counts) {
                        live_counts->account(key);
                    }
                });
            std::sort(keys.begin(), keys.end());
            write_value<uint64_t>(
                output, static_cast<uint64_t>(keys.size()));
            BufferedRecordWriter<BasicCheckpointRecord> writer(output);
            for (size_t index = 0; index < keys.size(); ++index) {
                const BasicBlockInfo* info = basic_metadata_.find(keys[index]);
                if (info == NULL) {
                    throw std::logic_error(
                        "basic metadata changed during checkpoint save");
                }
                BasicCheckpointRecord record;
                record.key = keys[index];
                record.pba = info->pba;
                writer.append(record);
            }
            writer.flush();
            write_live_page_extents(live_pages_path, keys);
        }
    }

    write_value<uint64_t>(output, static_cast<uint64_t>(rr_cursor_));
    write_value<uint64_t>(output, logical_timestamp_);
    write_value<uint64_t>(output, user_writes_);
    write_value<uint64_t>(output, migration_writes_);
    write_value<uint64_t>(output, gc_writes_);
    write_value<uint64_t>(output, invalidated_pages_);
    write_value<uint64_t>(output, gc_count_);
    write_value<uint64_t>(output, prefill_writes_);
    write_value<uint64_t>(output, trigger_checks_);
    write_value<uint64_t>(output, minimum_free_segments_);
    write_value<uint64_t>(output, gc_threshold_unmet_count_);
    write_bool(output, gc_deferred_);
    write_value<uint64_t>(output, deferred_gc_checks_);
    write_bool(output, prefill_protocol_seen_);
    write_bool(output, measurement_phase_started_);
    write_value<uint64_t>(output, expected_prefill_wss_);
    write_value<uint64_t>(output, sepgc_host_stream_appends_);
    write_value<uint64_t>(output, sepgc_gc_stream_appends_);
    write_value<uint64_t>(output, sepbit_first_write_class2_count_);
    write_vector<uint64_t>(output, class1_lifespans_);
    write_value<double>(output, avg_segment_lifespan_);
    write_value<uint64_t>(output, peak_metadata_bytes_);
    if (adaptive_policy()) {
        // Reserved scalar in the retained MINOS checkpoint layout.
        write_value<uint64_t>(output, 0);
    }
    if (minos_policy_) {
        checkpoint_format::write_minos_state(
            output, minos_policy_->checkpoint_state());
        write_value<uint64_t>(output, peak_metadata_bytes_);
    }
    output.close();
    if (!output) {
        throw std::runtime_error("failed to close SSD checkpoint: " + path);
    }
    if (live_counts) {
        write_live_count_output(
            *live_counts,
            live_counts_output_path,
            static_cast<uint64_t>(active_metadata_size()));
    }
}

void Simulator::load_checkpoint(const std::string& path) {
    std::ifstream input(path.c_str(), std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open SSD checkpoint: " + path);
    }
    const uint32_t magic_size = read_value<uint32_t>(input);
    const char* expected_magic =
        (config_.placement == PlacementKind::MINOS)
        ? checkpoint_format::v3_magic()
        : checkpoint_format::v2_magic();
    if (magic_size != std::strlen(expected_magic)) {
        throw std::runtime_error("unsupported SSD checkpoint header");
    }
    std::string magic(magic_size, '\0');
    input.read(&magic[0], magic_size);
    if (!input || magic != expected_magic) {
        throw std::runtime_error("unsupported SSD checkpoint header");
    }

    require_equal(
        read_value<uint32_t>(input),
        static_cast<uint32_t>(config_.placement), "placement");
    require_equal(
        read_value<uint32_t>(input),
        static_cast<uint32_t>(config_.gc), "GC policy");
    require_equal(
        read_value<uint32_t>(input), config_.segment_size, "segment size");
    require_equal(
        read_value<uint32_t>(input), open_stream_count_, "open streams");
    require_equal(
        read_value<uint64_t>(input), config_.ssd_capacity, "capacity");
    require_equal(
        read_value<uint64_t>(input), gc_trigger_segments_, "GC trigger");

    const uint64_t segment_count = read_value<uint64_t>(input);
    require_equal(segment_count, segment_count_, "segment count");
    segments_.clear();
    segments_.reserve(segment_count_);
    adaptive_unit_stamp_.clear();
    if (adaptive_policy()) {
        adaptive_unit_stamp_.reserve(segment_count_);
    }
    for (uint64_t index = 0; index < segment_count; ++index) {
        if (adaptive_policy()) {
            uint64_t policy_unit_stamp = 0;
            segments_.push_back(read_adaptive_segment(
                input, &policy_unit_stamp));
            adaptive_unit_stamp_.push_back(policy_unit_stamp);
        } else {
            segments_.push_back(read_segment(input));
        }
    }
    physical_slots_.assign(
        static_cast<size_t>(config_.ssd_capacity), INVALID_VBA);
    free_segment_ids_ = read_vector<uint32_t>(input, segment_count_);
    sealed_segment_ids_ = read_vector<uint32_t>(input, segment_count_);
    dirty_segment_ids_ = read_vector<uint32_t>(input, segment_count_);
    open_segment_ids_ = read_vector<uint32_t>(input, open_stream_count_);
    require_equal(open_segment_ids_.size(), open_stream_count_, "open slots");
    if (!adaptive_policy()) {
        group_manager_.clear_sealed_counts();
        for (size_t index = 0; index < sealed_segment_ids_.size(); ++index) {
            const uint32_t segment_id = sealed_segment_ids_[index];
            if (segment_id >= segment_count_) {
                throw std::runtime_error(
                    "SSD checkpoint sealed Segment ID is out of range");
            }
            group_manager_.on_seal(segments_[segment_id].class_id);
        }
    }

    const uint64_t metadata_count = read_value<uint64_t>(input);
    if (metadata_count > max_admissible_wss_blocks_ || metadata_count > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("SSD checkpoint metadata count is unsafe");
    }
    basic_metadata_ = FlatHashMap<uint64_t, BasicBlockInfo, false>();
    sepbit_metadata_ = FlatHashMap<uint64_t, SepBITBlockInfo, false>();
    adaptive_metadata_ = FlatHashMap<uint64_t, AdaptiveBlockInfo, false>();
    std::vector<uint32_t> loaded_valid_by_segment(segment_count_, 0);
    const auto accept_loaded_mapping = [&]
        (uint64_t key, uint64_t pba) {
        if (pba >= physical_slots_.size()) {
            throw std::runtime_error(
                "SSD checkpoint metadata contains an out-of-range PBA");
        }
        const uint32_t segment_id = static_cast<uint32_t>(
            pba / config_.segment_size);
        const uint32_t offset = static_cast<uint32_t>(
            pba % config_.segment_size);
        const SegmentMeta& segment = segments_[segment_id];
        if (segment.state == SegmentState::FREE || offset >= segment.used_blocks) {
            throw std::runtime_error(
                "SSD checkpoint metadata points outside a used Segment");
        }
        if (physical_slots_[static_cast<size_t>(pba)] != INVALID_VBA) {
            throw std::runtime_error(
                "SSD checkpoint metadata contains a duplicate PBA");
        }
        physical_slots_[static_cast<size_t>(pba)] = key;
        ++loaded_valid_by_segment[segment_id];
    };
    if (config_.placement == PlacementKind::SEPBIT) {
        sepbit_metadata_.reserve(metadata_reserve_entries(metadata_count));
        read_metadata_records<SepBITCheckpointRecord>(
            input, metadata_count,
            [&](const SepBITCheckpointRecord& record) {
            const uint64_t key = record.key;
            if (sepbit_metadata_.find(key) != NULL) {
                throw std::runtime_error(
                    "SSD checkpoint metadata contains a duplicate VBA");
            }
            accept_loaded_mapping(key, record.pba);
            SepBITBlockInfo& value = sepbit_metadata_[key];
            value.pba = record.pba;
            value.last_user_write_timestamp =
                record.last_user_write_timestamp;
        });
    } else if (config_.placement == PlacementKind::MINOS) {
        // The frozen estimate is part of the replay contract and keeps a
        // continuous run and a checkpoint-resumed run on the same exact
        // container geometry.  Fall back to the observed count only when a
        // checkpoint legitimately exceeds that estimate.
        adaptive_metadata_.reserve(metadata_reserve_entries(metadata_count));
        {
            read_metadata_records<MinosCheckpointRecord>(
                input, metadata_count,
                [&](const MinosCheckpointRecord& record) {
                if (record.reserved[0] != 0 ||
                    record.reserved[1] != 0 ||
                    record.group >= ssd_policy::minos::MINOS_PHYSICAL_STREAMS ||
                    record.category >= ssd_policy::minos::MINOS_VIRTUAL_STREAMS ||
                    record.frequency_bits >= ssd_policy::minos::MINOS_USER_VIRTUAL_STREAMS ||
                    record.reserved_policy != 0 ||
                    adaptive_metadata_.find(record.key) != NULL) {
                    throw std::runtime_error(
                        "invalid or duplicate MINOS checkpoint metadata");
                }
                accept_loaded_mapping(record.key, record.pba);
                const uint32_t segment_id = static_cast<uint32_t>(
                    record.pba / config_.segment_size);
                if (segments_[segment_id].class_id != record.group + 1) {
                    throw std::runtime_error(
                        "MINOS checkpoint page group disagrees with its Segment");
                }
                AdaptiveBlockInfo& value = adaptive_metadata_[record.key];
                value.pba = record.pba;
                value.policy_state.group = record.group;
                value.policy_state.gc_count = record.gc_count;
                value.policy_state.category = record.category;
                value.policy_state.flags = record.flags;
                value.policy_state.frequency_epoch = record.frequency_epoch;
                value.policy_state.frequency_bits = record.frequency_bits;
                value.policy_state.first_ingress = record.first_ingress;
                value.policy_state.last_ingress = record.last_ingress;
            });
        }
    } else {
        basic_metadata_.reserve(metadata_reserve_entries(metadata_count));
        read_metadata_records<BasicCheckpointRecord>(
            input, metadata_count,
            [&](const BasicCheckpointRecord& record) {
            const uint64_t key = record.key;
            if (basic_metadata_.find(key) != NULL) {
                throw std::runtime_error(
                    "SSD checkpoint metadata contains a duplicate VBA");
            }
            accept_loaded_mapping(key, record.pba);
            BasicBlockInfo& value = basic_metadata_[key];
            value.pba = record.pba;
        });
    }

    for (uint32_t segment_id = 0;
         segment_id < segment_count_; ++segment_id) {
        if (loaded_valid_by_segment[segment_id] !=
            segments_[segment_id].valid_blocks) {
            throw std::runtime_error(
                "SSD checkpoint Segment valid-page count disagrees with metadata");
        }
    }

    const uint64_t raw_rr_cursor = read_value<uint64_t>(input);
    if (raw_rr_cursor >= open_stream_count_) {
        throw std::runtime_error("SSD checkpoint round-robin cursor is invalid");
    }
    rr_cursor_ = static_cast<size_t>(raw_rr_cursor);
    logical_timestamp_ = read_value<uint64_t>(input);
    user_writes_ = read_value<uint64_t>(input);
    migration_writes_ = read_value<uint64_t>(input);
    gc_writes_ = read_value<uint64_t>(input);
    invalidated_pages_ = read_value<uint64_t>(input);
    gc_count_ = read_value<uint64_t>(input);
    prefill_writes_ = read_value<uint64_t>(input);
    trigger_checks_ = read_value<uint64_t>(input);
    minimum_free_segments_ = read_value<uint64_t>(input);
    gc_threshold_unmet_count_ = read_value<uint64_t>(input);
    gc_deferred_ = read_bool(input);
    deferred_gc_checks_ = read_value<uint64_t>(input);
    prefill_protocol_seen_ = read_bool(input);
    measurement_phase_started_ = read_bool(input);
    expected_prefill_wss_ = read_value<uint64_t>(input);
    sepgc_host_stream_appends_ = read_value<uint64_t>(input);
    sepgc_gc_stream_appends_ = read_value<uint64_t>(input);
    sepbit_first_write_class2_count_ = read_value<uint64_t>(input);
    class1_lifespans_ = read_vector<uint64_t>(input, 15);
    avg_segment_lifespan_ = read_value<double>(input);
    const uint64_t checkpoint_peak_metadata_bytes = read_value<uint64_t>(input);
    // A fixed-policy v2 checkpoint may have been produced by the former
    // power-of-two map.  Its historical rehash peak is not a bound for the
    // compact table reconstructed by this binary.  Recompute that structural
    // estimate after loading.  Adaptive v3 keeps the same representation and
    // therefore retains its measured historical peak.
    peak_metadata_bytes_ = adaptive_policy()
        ? checkpoint_peak_metadata_bytes
        : 0;
    if (adaptive_policy()) {
        require_equal(read_value<uint64_t>(input), 0, "reserved policy writes");
    }
    if (minos_policy_) {
        const ssd_policy::minos::PolicyState state =
            checkpoint_format::read_minos_state(input, segment_count_);
        minos_policy_->restore(state);
        group_manager_.configure_dynamic(
            open_stream_count_, ssd_policy::minos::MINOS_PHYSICAL_STREAMS);
        for (size_t index = 0; index < sealed_segment_ids_.size(); ++index) {
            const uint32_t segment_id = sealed_segment_ids_[index];
            if (segment_id >= segment_count_ ||
                segments_[segment_id].class_id == 0 ||
                segments_[segment_id].class_id >
                    ssd_policy::minos::MINOS_PHYSICAL_STREAMS) {
                throw std::runtime_error(
                    "MINOS checkpoint sealed Segment group is invalid");
            }
            group_manager_.on_seal(segments_[segment_id].class_id);
        }
        require_equal(
            read_value<uint64_t>(input), peak_metadata_bytes_,
            "trailing structural peak");
    }
    if (input.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("SSD checkpoint has trailing bytes");
    }

    in_gc_ = false;
    pending_rewrite_vba_ = INVALID_VBA;

    timing_ = SimulatorTiming();
    last_metadata_capacity_ = active_metadata_capacity();
    update_peak_metadata_estimate();
    // Metadata records were range-, uniqueness-, ownership- and per-Segment
    // count-checked while reconstructing physical_slots_.  The remaining
    // structural checks do not need a second scan over every used PBA and
    // every hash entry.
    check_invariants(false);
}

void Simulator::write_live_pages(const std::string& path) const {
    std::vector<std::pair<uint64_t, uint8_t> > pages;
    pages.reserve(active_metadata_size());
    if (config_.placement == PlacementKind::SEPBIT) {
        sepbit_metadata_.for_each(
            [&](uint64_t key, const SepBITBlockInfo&) {
                pages.push_back(std::make_pair(key, 0));
            });
    } else if (config_.placement == PlacementKind::MINOS) {
        adaptive_metadata_.for_each(
            [&](uint64_t key, const AdaptiveBlockInfo&) {
                pages.push_back(std::make_pair(key, 0));
            });
    } else {
        basic_metadata_.for_each(
            [&](uint64_t key, const BasicBlockInfo&) {
                pages.push_back(std::make_pair(key, 0));
            });
    }
    std::sort(
        pages.begin(), pages.end(),
        [](const std::pair<uint64_t, uint8_t>& left,
           const std::pair<uint64_t, uint8_t>& right) {
            return left.first < right.first;
        });
    write_live_page_extents(path, pages);
}

void Simulator::write_live_counts(
    const std::string& layout_path,
    const std::string& output_path) const {
    LiveCountTable counts = load_live_count_layout(layout_path);
    if (config_.placement == PlacementKind::SEPBIT) {
        sepbit_metadata_.for_each(
            [&](uint64_t key, const SepBITBlockInfo&) {
                counts.account(key);
            });
    } else if (config_.placement == PlacementKind::MINOS) {
        adaptive_metadata_.for_each(
            [&](uint64_t key, const AdaptiveBlockInfo&) {
                counts.account(key);
            });
    } else {
        basic_metadata_.for_each(
            [&](uint64_t key, const BasicBlockInfo&) {
                counts.account(key);
            });
    }
    write_live_count_output(
        counts, output_path, static_cast<uint64_t>(active_metadata_size()));
}

}  // namespace wasp

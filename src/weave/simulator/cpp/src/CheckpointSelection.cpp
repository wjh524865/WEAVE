#include "CheckpointSelection.hpp"
#include "CheckpointFormat.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace wasp {

namespace {

const char SELECTION_SCHEMA[] = "# wasp-live-segment-selection-v1";
const char SELECTED_LIVE_PAGES_HEADER[] =
    "# wasp-selected-live-pages-v1 block_size_bytes=4096 "
    "record_bytes=20 encoding=native_u32_move_u64_vba_length";
const uint64_t PLACEMENT_CHUNK_BLOCKS = 256;
const std::size_t METADATA_BUFFER_BYTES = 8 * 1024 * 1024;

template <typename T>
T read_value(std::istream& input) {
    T value;
    input.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!input) {
        throw std::runtime_error("truncated SSD checkpoint");
    }
    return value;
}

template <typename T>
void write_value(std::ostream& output, const T& value) {
    output.write(reinterpret_cast<const char*>(&value), sizeof(T));
    if (!output) {
        throw std::runtime_error("failed to write selected live pages");
    }
}

void require_equal(uint64_t actual, uint64_t expected, const char* label) {
    if (actual != expected) {
        throw std::runtime_error(
            std::string("SSD checkpoint ") + label + " mismatch");
    }
}

uint64_t file_size(const std::string& path) {
    std::ifstream input(path.c_str(), std::ios::binary | std::ios::ate);
    if (!input) {
        throw std::runtime_error("cannot stat file: " + path);
    }
    const std::streampos size = input.tellg();
    if (size < 0) {
        throw std::runtime_error("cannot stat file: " + path);
    }
    return static_cast<uint64_t>(size);
}

void skip_bytes(std::istream& input, uint64_t bytes) {
    while (bytes > 0) {
        const uint64_t chunk = std::min<uint64_t>(
            bytes,
            static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max()));
        input.seekg(static_cast<std::streamoff>(chunk), std::ios::cur);
        if (!input) {
            throw std::runtime_error("truncated SSD checkpoint");
        }
        bytes -= chunk;
    }
}

void skip_u32_vector(std::istream& input, uint64_t maximum) {
    const uint64_t count = read_value<uint64_t>(input);
    if (count > maximum) {
        throw std::runtime_error("SSD checkpoint vector exceeds expected size");
    }
    skip_bytes(input, count * sizeof(uint32_t));
}

uint64_t segment_key(uint64_t disk_num, uint64_t segment_index) {
    return (disk_num << 32) | segment_index;
}

struct SelectionTable {
    std::unordered_map<uint64_t, uint32_t> move_by_segment;
    std::unordered_map<uint64_t, uint32_t> segment_count_by_volume;
};

SelectionTable load_selection(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open live Segment selection: " + path);
    }
    std::string line;
    if (!std::getline(input, line) || line != SELECTION_SCHEMA) {
        throw std::runtime_error("invalid live Segment selection schema");
    }
    if (!std::getline(input, line) || line != "move_index\tcompact_volume_id\tsegment_index\tsegment_count") {
        throw std::runtime_error("invalid live Segment selection columns");
    }
    SelectionTable result;
    std::unordered_set<uint32_t> moves;
    while (std::getline(input, line)) {
        std::istringstream row(line);
        uint64_t move_index = 0;
        uint64_t disk_num = 0;
        uint64_t segment_index = 0;
        uint64_t segment_count = 0;
        char separator = '\0';
        if (!(row >> move_index) || !row.get(separator) || separator != '\t' || !(row >> disk_num) || !row.get(separator) || separator != '\t' || !(row >> segment_index) || !row.get(separator) || separator != '\t' || !(row >> segment_count) || row.peek() != std::char_traits<char>::eof() || move_index > std::numeric_limits<uint32_t>::max() || disk_num > MAX_DISK_NUM || segment_count == 0 || segment_count > std::numeric_limits<uint32_t>::max() || segment_index >= segment_count) {
            throw std::runtime_error("invalid live Segment selection row");
        }
        const uint32_t compact_move = static_cast<uint32_t>(move_index);
        const uint64_t key = segment_key(disk_num, segment_index);
        if (!result.move_by_segment.emplace(key, compact_move).second || !moves.insert(compact_move).second) {
            throw std::runtime_error(
                "live Segment selection repeats a Segment or move index");
        }
        const std::pair<std::unordered_map<uint64_t, uint32_t>::iterator, bool>
            volume = result.segment_count_by_volume.emplace(
                disk_num, static_cast<uint32_t>(segment_count));
        if (!volume.second && volume.first->second != segment_count) {
            throw std::runtime_error(
                "live Segment selection has inconsistent Volume geometry");
        }
    }
    if (result.move_by_segment.empty()) {
        throw std::runtime_error("live Segment selection contains no rows");
    }
    return result;
}

struct SelectedPage {
    uint64_t vba;
    uint32_t move_index;
};

template <std::size_t RecordBytes>
void scan_metadata(
    std::istream& input,
    uint64_t count,
    const SelectionTable& selection,
    std::vector<SelectedPage>* selected) {
    const std::size_t records_per_buffer =
        std::max<std::size_t>(1, METADATA_BUFFER_BYTES / RecordBytes);
    std::vector<unsigned char> buffer(records_per_buffer * RecordBytes);
    uint64_t remaining = count;
    while (remaining > 0) {
        const std::size_t records = static_cast<std::size_t>(
            std::min<uint64_t>(remaining, records_per_buffer));
        const std::size_t bytes = records * RecordBytes;
        input.read(reinterpret_cast<char*>(&buffer[0]), bytes);
        if (!input) {
            throw std::runtime_error("truncated SSD checkpoint metadata");
        }
        for (std::size_t index = 0; index < records; ++index) {
            uint64_t vba = 0;
            std::memcpy(&vba, &buffer[index * RecordBytes], sizeof(vba));
            const uint64_t disk_num = vba >> LBA_BITS;
            const std::unordered_map<uint64_t, uint32_t>::const_iterator volume =
                selection.segment_count_by_volume.find(disk_num);
            if (volume == selection.segment_count_by_volume.end()) {
                continue;
            }
            const uint64_t lba = vba & (LBA_LIMIT - 1);
            const uint64_t segment_index =
                (lba / PLACEMENT_CHUNK_BLOCKS) % volume->second;
            const std::unordered_map<uint64_t, uint32_t>::const_iterator move =
                selection.move_by_segment.find(
                    segment_key(disk_num, segment_index));
            if (move != selection.move_by_segment.end()) {
                SelectedPage page;
                page.vba = vba;
                page.move_index = move->second;
                selected->push_back(page);
            }
        }
        remaining -= records;
    }
}

}  // namespace

CheckpointSelectionResult::CheckpointSelectionResult()
    : checkpoint_read_bytes(0), metadata_entries_scanned(0), selection_rows(0),
      selected_live_pages(0), selected_extent_records(0),
      selected_extent_write_bytes(0) {}

CheckpointSelectionResult extract_selected_live_pages(const Config& config) {
    const SelectionTable selection = load_selection(
        config.live_segment_selection);
    std::ifstream input(config.checkpoint_extract.c_str(), std::ios::binary);
    if (!input) {
        throw std::runtime_error(
            "cannot open SSD checkpoint: " + config.checkpoint_extract);
    }
    const uint32_t magic_size = read_value<uint32_t>(input);
    const bool adaptive = config.placement == PlacementKind::MINOS;
    const char* expected_magic = adaptive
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
    require_equal(read_value<uint32_t>(input),
                  static_cast<uint32_t>(config.placement), "placement");
    require_equal(read_value<uint32_t>(input),
                  static_cast<uint32_t>(config.gc), "GC policy");
    require_equal(read_value<uint32_t>(input), config.segment_size,
                  "segment size");
    const uint32_t frontier_budget = adaptive
        ? config.max_open_segments
        : config.open_segments;
    require_equal(read_value<uint32_t>(input), frontier_budget,
                  "open streams");
    require_equal(read_value<uint64_t>(input), config.ssd_capacity,
                  "capacity");
    const uint64_t checkpoint_gc_trigger = read_value<uint64_t>(input);
    if (config.gc_trigger_segments != 0) {
        require_equal(checkpoint_gc_trigger, config.gc_trigger_segments,
                      "GC trigger");
    }

    const uint64_t segment_count = read_value<uint64_t>(input);
    require_equal(
        segment_count, config.ssd_capacity / config.segment_size,
        "segment count");
    // v3 adds the adaptive-policy seal clock to each field-wise Segment record.
    skip_bytes(input, segment_count *
        (adaptive ? 50ULL : 42ULL));
    skip_u32_vector(input, segment_count);
    skip_u32_vector(input, segment_count);
    skip_u32_vector(input, segment_count);
    skip_u32_vector(input, frontier_budget);

    const uint64_t metadata_count = read_value<uint64_t>(input);
    std::vector<SelectedPage> selected;
    selected.reserve(static_cast<std::size_t>(std::min<uint64_t>(
        metadata_count, 16ULL * 1024ULL * 1024ULL)));
    if (config.placement == PlacementKind::SEPBIT) {
        scan_metadata<checkpoint_format::SEPBIT_METADATA_RECORD_BYTES>(
            input, metadata_count, selection, &selected);
    } else if (config.placement == PlacementKind::MINOS) {
        scan_metadata<checkpoint_format::MINOS_METADATA_RECORD_BYTES>(
            input, metadata_count, selection, &selected);
    } else {
        scan_metadata<checkpoint_format::BASIC_METADATA_RECORD_BYTES>(
            input, metadata_count, selection, &selected);
    }
    const std::streampos scanned_position = input.tellg();
    if (scanned_position < 0) {
        throw std::runtime_error("cannot determine checkpoint scan position");
    }

    std::sort(
        selected.begin(), selected.end(),
        [](const SelectedPage& left, const SelectedPage& right) {
            return left.move_index < right.move_index ||
                (left.move_index == right.move_index && left.vba < right.vba);
        });
    std::ofstream output(
        config.selected_live_pages_out.c_str(),
        std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "cannot create selected live-page output: " +
            config.selected_live_pages_out);
    }
    output << SELECTED_LIVE_PAGES_HEADER << "\n";
    uint64_t extent_records = 0;
    std::size_t index = 0;
    while (index < selected.size()) {
        const uint32_t move_index = selected[index].move_index;
        const uint64_t first = selected[index].vba;
        const uint64_t disk_num = first >> LBA_BITS;
        uint64_t length = 1;
        while (
            index + length < selected.size() &&
            selected[index + length].move_index == move_index &&
            selected[index + length].vba == first + length &&
            (selected[index + length].vba >> LBA_BITS) == disk_num
        ) {
            ++length;
        }
        write_value<uint32_t>(output, move_index);
        write_value<uint64_t>(output, first);
        write_value<uint64_t>(output, length);
        ++extent_records;
        index += static_cast<std::size_t>(length);
    }
    output.close();
    if (!output) {
        throw std::runtime_error(
            "failed to close selected live-page output: " +
            config.selected_live_pages_out);
    }

    CheckpointSelectionResult result;
    result.checkpoint_read_bytes = static_cast<uint64_t>(scanned_position);
    result.metadata_entries_scanned = metadata_count;
    result.selection_rows = selection.move_by_segment.size();
    result.selected_live_pages = selected.size();
    result.selected_extent_records = extent_records;
    result.selected_extent_write_bytes = file_size(
        config.selected_live_pages_out);
    return result;
}

}  // namespace wasp

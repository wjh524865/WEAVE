#ifndef WASP_TRACE_SEGMENT_SELECTION_HPP
#define WASP_TRACE_SEGMENT_SELECTION_HPP

#include "GlobalTrace.hpp"
#include <map>
#include <sstream>
#include <utility>

namespace wasp_trace {

// A selected Segment retains its original Volume/chunk addressing. Only the
// private WSS bitmap is compacted, never the published trace's logical LBAs.
class SegmentSelection {
public:
    struct Volume {
        std::uint64_t segment_count = 0, total_pages = 0;
        std::map<std::uint64_t, std::uint64_t> bases;
    };
    std::map<std::uint64_t, Volume> volumes;
    std::uint64_t bitmap_pages = 0, scanned_records = 0, selected_records = 0;

    explicit SegmentSelection(const std::string& path) {
        if (path.empty()) return;
        std::ifstream input(path.c_str());
        std::string line;
        if (!std::getline(input, line) || line != "# wasp-global-segment-selection-v1" ||
            !std::getline(input, line) || line != "compact_volume_id\tsegment_count\tsegment_index\ttotal_pages")
            throw std::runtime_error("invalid Segment selection header");
        while (std::getline(input, line)) {
            std::istringstream row(line);
            std::string raw[4], extra;
            if (!(row >> raw[0] >> raw[1] >> raw[2] >> raw[3]) || (row >> extra))
                throw std::runtime_error("invalid Segment selection row");
            std::uint64_t values[4];
            for (int i = 0; i != 4; ++i)
                values[i] = parse_u64_span(raw[i], 0, raw[i].size(), "selection field");
            const std::uint64_t id = values[0], count = values[1], index = values[2], pages = values[3];
            if (!count || index >= count || !pages || pages % 256)
                throw std::runtime_error("invalid Segment selection geometry");
            Volume& volume = volumes[id];
            if (volume.segment_count && (volume.segment_count != count || volume.total_pages != pages))
                throw std::runtime_error("inconsistent Segment selection Volume");
            volume.segment_count = count; volume.total_pages = pages;
            const std::uint64_t chunks = pages / 256;
            if (index >= chunks || !volume.bases.emplace(index, bitmap_pages).second)
                throw std::runtime_error("duplicate or empty selected Segment");
            const std::uint64_t capacity = ((chunks - 1 - index) / count + 1) * 256;
            if (capacity > std::numeric_limits<std::uint64_t>::max() - bitmap_pages)
                throw std::runtime_error("Segment bitmap size overflows");
            bitmap_pages += capacity;
        }
        if (input.bad() || volumes.empty()) throw std::runtime_error("empty or unreadable Segment selection");
    }

    bool enabled() const { return !volumes.empty(); }
    bool contains(const GlobalTraceRecord& record) const {
        const auto volume = volumes.find(record.compact_volume_id);
        return volume != volumes.end() && volume->second.bases.count(
            (record.lba_sectors / 2048) % volume->second.segment_count);
    }

    std::uint64_t bitmap_page(const GlobalTraceRecord& record, std::uint64_t local_page) const {
        const Volume& volume = volumes.at(record.compact_volume_id);
        const std::uint64_t index = (record.lba_sectors / 2048) % volume.segment_count;
        return volume.bases.at(index) + (local_page / 256 / volume.segment_count) * 256 + local_page % 256;
    }

    void filter(const std::string& source, const std::string& destination,
                std::uint64_t start, std::uint64_t end, std::uint64_t progress) {
        std::ofstream output(destination.c_str(), std::ios::binary);
        if (!output) throw std::runtime_error("cannot create Segment subset spool");
        output << GLOBAL_TRACE_HEADER << '\n';
        scan_global_trace(source, progress, "select-segments", [&](const GlobalTraceRecord& record) {
            if (record.timestamp_us >= end) return false;
            if (record.timestamp_us < start) return true;
            ++scanned_records;
            if (!contains(record)) return true;
            ++selected_records;
            output << record.timestamp_us << '\t' << record.compact_volume_id << '\t'
                   << record.lba_sectors << '\t' << record.length_sectors << '\n';
            return true;
        });
        output.close();
        if (!output) throw std::runtime_error("cannot finish Segment subset spool");
        if (!selected_records) throw std::runtime_error("selected Segments have no writes");
    }
};
}  // namespace wasp_trace
#endif

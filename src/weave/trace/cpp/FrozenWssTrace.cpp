#include "GlobalTrace.hpp"
#include "SegmentSelection.hpp"
#include "PageBitmap.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

const char* const CATALOG_SCHEMA = "# wasp-frozen-wss-catalog-v1";
const char* const STATS_SCHEMA = "wasp-frozen-wss-trace-native-stats-v1";
const char* const ARRIVALS_SCHEMA = "wasp-global-trace-arrivals-v1";
const char* const TIME_INDEX_SCHEMA = "wasp-global-trace-time-index-v1";
const std::uint64_t SECTORS_PER_4K = 8;
const std::uint64_t CHUNK_SIZE_SECTORS = 2048;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

std::uint64_t checked_add(
    std::uint64_t left,
    std::uint64_t right,
    const char* label) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        fail(std::string(label) + " overflows uint64");
    }
    return left + right;
}

std::uint64_t checked_mul(
    std::uint64_t left,
    std::uint64_t right,
    const char* label) {
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
        fail(std::string(label) + " overflows uint64");
    }
    return left * right;
}

std::uint64_t parse_u64(const std::string& text, const char* label) {
    return wasp_trace::parse_u64_span(text, 0, text.size(), label);
}

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t start = 0;
    while (true) {
        const std::size_t tab = line.find('\t', start);
        fields.push_back(line.substr(
            start,
            tab == std::string::npos ? std::string::npos : tab - start));
        if (tab == std::string::npos) return fields;
        start = tab + 1;
    }
}

struct Args {
    std::string trace_path;
    std::string catalog_path;
    std::string bitmap_path;
    std::string output_trace_path;
    std::string arrivals_path;
    std::string time_index_path;
    std::string stats_path;
    std::string segment_selection_path;
    std::uint64_t start_us = 0;
    std::uint64_t cutoff_us = 0;
    std::uint64_t end_us = 0;
    std::uint64_t index_interval_seconds = 3600;
    std::uint64_t progress_every_records = 1000000;
};

void require_value(int index, int argc, const std::string& option) {
    if (index + 1 >= argc) fail("missing value for " + option);
}

Args parse_args(int argc, char** argv) {
    Args args;
    for (int index = 1; index < argc; ++index) {
        const std::string option(argv[index]);
        if (option == "--help") {
            std::cout
                << "frozen_wss_trace --trace PATH --catalog PATH --bitmap PATH "
                << "--output-trace PATH --arrivals PATH --time-index PATH "
                << "--stats PATH --start-us N --cutoff-us N --end-us N "
                << "--index-interval-seconds N --progress-every-records N "
                << "[--segment-selection PATH]\n";
            std::exit(0);
        }
        require_value(index, argc, option);
        const std::string value(argv[++index]);
        if (option == "--trace") args.trace_path = value;
        else if (option == "--catalog") args.catalog_path = value;
        else if (option == "--bitmap") args.bitmap_path = value;
        else if (option == "--output-trace") args.output_trace_path = value;
        else if (option == "--arrivals") args.arrivals_path = value;
        else if (option == "--time-index") args.time_index_path = value;
        else if (option == "--stats") args.stats_path = value;
        else if (option == "--segment-selection") args.segment_selection_path = value;
        else if (option == "--start-us") {
            args.start_us = parse_u64(value, "start-us");
        } else if (option == "--cutoff-us") {
            args.cutoff_us = parse_u64(value, "cutoff-us");
        } else if (option == "--end-us") {
            args.end_us = parse_u64(value, "end-us");
        } else if (option == "--index-interval-seconds") {
            args.index_interval_seconds = parse_u64(
                value, "index-interval-seconds");
        } else if (option == "--progress-every-records") {
            args.progress_every_records = parse_u64(
                value, "progress-every-records");
        } else {
            fail("unknown option: " + option);
        }
    }
    if (
        args.trace_path.empty() || args.catalog_path.empty() ||
        args.bitmap_path.empty() || args.output_trace_path.empty() ||
        args.arrivals_path.empty() || args.time_index_path.empty() ||
        args.stats_path.empty()) {
        fail("all input, intermediate, and output paths are required");
    }
    if (
        args.start_us >= args.cutoff_us || args.cutoff_us >= args.end_us) {
        fail("start/cutoff/end must define two non-empty half-open windows");
    }
    if (!args.index_interval_seconds || !args.progress_every_records) {
        fail("index and progress intervals must be positive");
    }
    return args;
}

struct Volume {
    std::uint64_t compact_id = 0;
    std::uint64_t total_pages = 0;
    std::uint64_t base_page = 0;
};

struct Catalog {
    std::unordered_map<std::uint64_t, Volume> volumes;
    std::vector<std::uint64_t> ordered_ids;
    std::uint64_t total_pages = 0;
};

Catalog read_catalog(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) fail("cannot open frozen-WSS catalog: " + path);
    std::string line;
    if (!std::getline(input, line) || line != CATALOG_SCHEMA) {
        fail("unsupported frozen-WSS catalog");
    }
    if (
        !std::getline(input, line) ||
        line != "compact_volume_id\ttotal_pages\tbase_page") {
        fail("invalid frozen-WSS catalog columns");
    }
    Catalog catalog;
    std::uint64_t expected_base = 0;
    std::uint64_t previous_id = 0;
    bool have_previous = false;
    while (std::getline(input, line)) {
        if (line.empty()) fail("blank frozen-WSS catalog row");
        const std::vector<std::string> fields = split_tabs(line);
        if (fields.size() != 3) fail("invalid frozen-WSS catalog row");
        Volume volume;
        volume.compact_id = parse_u64(fields[0], "compact_volume_id");
        volume.total_pages = parse_u64(fields[1], "total_pages");
        volume.base_page = parse_u64(fields[2], "base_page");
        if (
            !volume.total_pages || volume.base_page != expected_base ||
            (have_previous && volume.compact_id <= previous_id) ||
            !catalog.volumes.emplace(volume.compact_id, volume).second) {
            fail("unordered or inconsistent frozen-WSS catalog");
        }
        catalog.ordered_ids.push_back(volume.compact_id);
        expected_base = checked_add(
            expected_base, volume.total_pages, "catalog pages");
        previous_id = volume.compact_id;
        have_previous = true;
    }
    if (catalog.volumes.empty()) fail("frozen-WSS catalog is empty");
    catalog.total_pages = expected_base;
    return catalog;
}

using wasp_trace::SparseBitmap;

struct Extent {
    const Volume* volume = nullptr;
    std::uint64_t first_local_page = 0;
    std::uint64_t last_local_page = 0;
    std::uint64_t first_global_page = 0;
    std::uint64_t last_global_page = 0;
};

bool resolve_extent(
    const Catalog& catalog,
    const wasp_trace::GlobalTraceRecord& record,
    Extent& extent,
    const wasp_trace::SegmentSelection& selection) {
    const auto found = catalog.volumes.find(record.compact_volume_id);
    if (found == catalog.volumes.end()) {
        fail("global trace references an unknown Volume");
    }
    if (!record.length_sectors) fail("global trace contains an empty request");
    const std::uint64_t final_sector = checked_add(
        record.lba_sectors, record.length_sectors - 1, "trace extent");
    if (
        record.lba_sectors / CHUNK_SIZE_SECTORS !=
        final_sector / CHUNK_SIZE_SECTORS) {
        fail("global trace request crosses a 1 MiB chunk");
    }
    extent.volume = &found->second;
    extent.first_local_page = record.lba_sectors / SECTORS_PER_4K;
    extent.last_local_page = final_sector / SECTORS_PER_4K;
    if (extent.last_local_page >= extent.volume->total_pages) return false;
    extent.first_global_page = checked_add(
        extent.volume->base_page,
        extent.first_local_page,
        "global first page");
    extent.last_global_page = checked_add(
        extent.volume->base_page,
        extent.last_local_page,
        "global last page");
    if (selection.enabled()) {
        extent.first_global_page = selection.bitmap_page(record, extent.first_local_page);
        extent.last_global_page = selection.bitmap_page(record, extent.last_local_page);
    }
    return true;
}

struct VolumeOutputStats {
    std::uint64_t requests = 0;
    std::uint64_t first_timestamp_us = 0;
};

class ArtifactWriter {
public:
    ArtifactWriter(const Args& args)
        : trace_(args.output_trace_path.c_str(), std::ios::binary),
          arrivals_(args.arrivals_path.c_str()),
          time_index_(args.time_index_path.c_str()),
          interval_us_(checked_mul(
              args.index_interval_seconds, 1000000, "index interval")),
          trace_offset_(std::strlen(wasp_trace::GLOBAL_TRACE_HEADER) + 1),
          record_count_(0), first_timestamp_us_(0), last_timestamp_us_(0),
          have_record_(false), have_bucket_(false), last_bucket_(0) {
        if (!trace_ || !arrivals_ || !time_index_) {
            fail("cannot create frozen-WSS output artifacts");
        }
        trace_ << wasp_trace::GLOBAL_TRACE_HEADER << '\n';
        arrivals_ << "# " << ARRIVALS_SCHEMA << "\n"
                  << "compact_volume_id\tfirst_write_timestamp_us\t"
                  << "first_record_index\tbyte_offset\n";
        time_index_ << "# " << TIME_INDEX_SCHEMA << "\n"
                    << "bucket_start_us\tfirst_timestamp_us\t"
                    << "record_index\tbyte_offset\n";
    }

    void emit(const wasp_trace::GlobalTraceRecord& record) {
        const std::string line =
            std::to_string(record.timestamp_us) + "\t" +
            std::to_string(record.compact_volume_id) + "\t" +
            std::to_string(record.lba_sectors) + "\t" +
            std::to_string(record.length_sectors) + "\n";
        VolumeOutputStats& volume = by_volume_[record.compact_volume_id];
        if (!volume.requests) {
            volume.first_timestamp_us = record.timestamp_us;
            arrivals_ << record.compact_volume_id << '\t'
                      << record.timestamp_us << '\t'
                      << record_count_ << '\t' << trace_offset_ << '\n';
        }
        const std::uint64_t bucket =
            (record.timestamp_us / interval_us_) * interval_us_;
        if (!have_bucket_ || bucket != last_bucket_) {
            time_index_ << bucket << '\t' << record.timestamp_us << '\t'
                        << record_count_ << '\t' << trace_offset_ << '\n';
            last_bucket_ = bucket;
            have_bucket_ = true;
        }
        if (!have_record_) {
            first_timestamp_us_ = record.timestamp_us;
            have_record_ = true;
        }
        last_timestamp_us_ = record.timestamp_us;
        trace_.write(line.data(), static_cast<std::streamsize>(line.size()));
        if (!trace_) fail("cannot write frozen-WSS output trace");
        trace_offset_ = checked_add(
            trace_offset_, line.size(), "output trace byte offset");
        ++record_count_;
        ++volume.requests;
    }

    std::uint64_t record_count() const { return record_count_; }
    std::uint64_t first_timestamp_us() const { return first_timestamp_us_; }
    std::uint64_t last_timestamp_us() const { return last_timestamp_us_; }
    bool have_record() const { return have_record_; }
    const std::map<std::uint64_t, VolumeOutputStats>& by_volume() const {
        return by_volume_;
    }

private:
    std::ofstream trace_;
    std::ofstream arrivals_;
    std::ofstream time_index_;
    std::uint64_t interval_us_;
    std::uint64_t trace_offset_;
    std::uint64_t record_count_;
    std::uint64_t first_timestamp_us_;
    std::uint64_t last_timestamp_us_;
    bool have_record_;
    bool have_bucket_;
    std::uint64_t last_bucket_;
    std::map<std::uint64_t, VolumeOutputStats> by_volume_;
};

struct Stats {
    std::uint64_t selection_source_records = 0, selected_source_records = 0;
    std::uint64_t bitmap_bytes = 0;
    std::uint64_t reference_wss_pages = 0;
    std::uint64_t pass1_records = 0;
    std::uint64_t window_source_records = 0;
    std::uint64_t dropped_out_of_capacity_records = 0;
    std::uint64_t prefix_source_requests = 0;
    std::uint64_t prefix_host_pages = 0;
    std::uint64_t post_source_requests = 0;
    std::uint64_t post_host_pages = 0;
    std::uint64_t post_fully_retained_requests = 0;
    std::uint64_t post_partially_retained_requests = 0;
    std::uint64_t post_excluded_requests = 0;
    std::uint64_t post_retained_pages = 0;
    std::uint64_t partial_output_fragments = 0;
};

void emit_partial_runs(
    const SparseBitmap& bitmap,
    const wasp_trace::GlobalTraceRecord& source,
    const Extent& extent,
    ArtifactWriter& output,
    Stats& stats) {
    const std::uint64_t source_end = checked_add(
        source.lba_sectors, source.length_sectors, "source extent end");
    std::uint64_t cursor = extent.first_global_page;
    while (cursor <= extent.last_global_page) {
        while (cursor <= extent.last_global_page && !bitmap.test(cursor)) {
            ++cursor;
        }
        if (cursor > extent.last_global_page) break;
        const std::uint64_t run_start = cursor;
        while (cursor < extent.last_global_page && bitmap.test(cursor + 1)) {
            ++cursor;
        }
        const std::uint64_t run_end = cursor;
        const std::uint64_t local_run_start =
            extent.first_local_page + (run_start - extent.first_global_page);
        const std::uint64_t local_run_end =
            extent.first_local_page + (run_end - extent.first_global_page);
        const std::uint64_t sector_start = std::max(
            source.lba_sectors,
            checked_mul(local_run_start, SECTORS_PER_4K, "run start"));
        const std::uint64_t sector_end = std::min(
            source_end,
            checked_mul(
                checked_add(local_run_end, 1, "run end page"),
                SECTORS_PER_4K,
                "run end"));
        if (sector_end <= sector_start) fail("empty retained partial extent");
        wasp_trace::GlobalTraceRecord fragment = source;
        fragment.lba_sectors = sector_start;
        fragment.length_sectors = sector_end - sector_start;
        output.emit(fragment);
        ++stats.partial_output_fragments;
        ++cursor;
    }
}

void write_stats(
    const Args& args,
    const Catalog& catalog,
    const Stats& stats,
    const ArtifactWriter& output) {
    std::ofstream stream(args.stats_path.c_str());
    if (!stream) fail("cannot create frozen-WSS native stats");
    stream << "# " << STATS_SCHEMA << "\nmetric\tvalue\n";
    const std::vector<std::pair<std::string, std::uint64_t> > metrics = {
        {"start_us", args.start_us},
        {"cutoff_us", args.cutoff_us},
        {"end_us", args.end_us},
        {"catalog_volume_count", catalog.ordered_ids.size()},
        {"catalog_total_pages", catalog.total_pages},
        {"bitmap_bytes", stats.bitmap_bytes},
        {"selection_source_records", stats.selection_source_records},
        {"selected_source_records", stats.selected_source_records},
        {"reference_wss_pages", stats.reference_wss_pages},
        {"pass1_records", stats.pass1_records},
        {"window_source_records", stats.window_source_records},
        {"dropped_out_of_capacity_records", stats.dropped_out_of_capacity_records},
        {"prefix_source_requests", stats.prefix_source_requests},
        {"prefix_host_pages", stats.prefix_host_pages},
        {"post_source_requests", stats.post_source_requests},
        {"post_host_pages", stats.post_host_pages},
        {"post_fully_retained_requests", stats.post_fully_retained_requests},
        {"post_partially_retained_requests", stats.post_partially_retained_requests},
        {"post_excluded_requests", stats.post_excluded_requests},
        {"post_retained_pages", stats.post_retained_pages},
        {"partial_output_fragments", stats.partial_output_fragments},
        {"output_write_request_count", output.record_count()},
        {"first_write_timestamp_us", output.first_timestamp_us()},
        {"last_write_timestamp_us", output.last_timestamp_us()},
    };
    for (const auto& item : metrics) {
        stream << item.first << '\t' << item.second << '\n';
    }
    stream << "volume\tcompact_volume_id\twrite_request_count\t"
           << "first_write_timestamp_us\n";
    for (std::uint64_t compact_id : catalog.ordered_ids) {
        const auto found = output.by_volume().find(compact_id);
        if (found == output.by_volume().end()) {
            stream << "volume\t" << compact_id << "\t0\t\n";
        } else {
            stream << "volume\t" << compact_id << '\t'
                   << found->second.requests << '\t'
                   << found->second.first_timestamp_us << '\n';
        }
    }
    if (!stream) fail("cannot write frozen-WSS native stats");
}

void run(const Args& args) {
    const Catalog catalog = read_catalog(args.catalog_path);
    wasp_trace::SegmentSelection selection(args.segment_selection_path);
    std::string trace = args.trace_path;
    if (selection.enabled()) {
        for (const auto& item : selection.volumes) {
            const auto volume = catalog.volumes.find(item.first);
            if (volume == catalog.volumes.end() || volume->second.total_pages != item.second.total_pages)
                fail("selected Segment geometry differs from source catalog");
        }
        trace = args.bitmap_path + ".selected.trace";
        selection.filter(args.trace_path, trace, args.start_us, args.end_us, args.progress_every_records);
    }
    SparseBitmap bitmap(args.bitmap_path, selection.enabled() ? selection.bitmap_pages : catalog.total_pages);
    Stats stats;
    stats.bitmap_bytes = bitmap.bytes();
    stats.selection_source_records = selection.scanned_records;
    stats.selected_source_records = selection.selected_records;

    wasp_trace::scan_global_trace(
        trace,
        args.progress_every_records,
        "freeze",
        [&](const wasp_trace::GlobalTraceRecord& record) {
            if (record.timestamp_us >= args.cutoff_us) return false;
            if (record.timestamp_us < args.start_us) return true;
            ++stats.pass1_records;
            Extent extent;
            if (!resolve_extent(catalog, record, extent, selection)) return true;
            stats.reference_wss_pages = checked_add(
                stats.reference_wss_pages,
                bitmap.mark_range(
                    extent.first_global_page, extent.last_global_page),
                "reference WSS pages");
            return true;
        });
    if (!stats.reference_wss_pages) fail("frozen prefix WSS is empty");

    ArtifactWriter output(args);
    wasp_trace::scan_global_trace(
        trace,
        args.progress_every_records,
        "filter",
        [&](const wasp_trace::GlobalTraceRecord& record) {
            if (record.timestamp_us >= args.end_us) return false;
            if (record.timestamp_us < args.start_us) return true;
            ++stats.window_source_records;
            Extent extent;
            if (!resolve_extent(catalog, record, extent, selection)) {
                ++stats.dropped_out_of_capacity_records;
                return true;
            }
            const std::uint64_t touched =
                extent.last_global_page - extent.first_global_page + 1;
            if (record.timestamp_us < args.cutoff_us) {
                ++stats.prefix_source_requests;
                stats.prefix_host_pages = checked_add(
                    stats.prefix_host_pages, touched, "prefix host pages");
                output.emit(record);
                return true;
            }
            ++stats.post_source_requests;
            stats.post_host_pages = checked_add(
                stats.post_host_pages, touched, "post host pages");
            const std::uint64_t retained = bitmap.count_range(
                extent.first_global_page, extent.last_global_page);
            stats.post_retained_pages = checked_add(
                stats.post_retained_pages, retained, "post retained pages");
            if (!retained) {
                ++stats.post_excluded_requests;
            } else if (retained == touched) {
                ++stats.post_fully_retained_requests;
                output.emit(record);
            } else {
                ++stats.post_partially_retained_requests;
                emit_partial_runs(bitmap, record, extent, output, stats);
            }
            return true;
        });
    if (!output.have_record()) fail("frozen-WSS output trace is empty");
    if (
        stats.post_fully_retained_requests +
            stats.post_partially_retained_requests +
            stats.post_excluded_requests !=
        stats.post_source_requests) {
        fail("post-window request accounting is inconsistent");
    }
    write_stats(args, catalog, stats, output);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(parse_args(argc, argv));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "frozen_wss_trace: " << error.what() << '\n';
        return 2;
    }
}

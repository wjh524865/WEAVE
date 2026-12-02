#include "GlobalTrace.hpp"
#include "PageBitmap.hpp"
#include "SegmentSelection.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace {
using U64 = std::uint64_t;
struct Counts { U64 live = 0, prefix_pages = 0, prefix_requests = 0, post_pages = 0, post_requests = 0; };
struct Args {
    std::string trace, selection, bitmap, stats, live;
    U64 start = 0, cutoff = 0, end = 0, progress = 1000000;
};
Args parse(int argc, char** argv) {
    Args result;
    for (int i = 1; i < argc; ++i) {
        const std::string option(argv[i]);
        if (option == "--help") {
            std::cout << "frozen_segment_stats --trace PATH --selection PATH --bitmap PATH --stats PATH "
                "--live-pages PATH --start-us N --cutoff-us N --end-us N [--progress-every-records N]\n";
            std::exit(0);
        }
        if (++i >= argc) throw std::runtime_error("missing value for " + option);
        const std::string value(argv[i]);
        if (option == "--trace") result.trace = value;
        else if (option == "--selection") result.selection = value;
        else if (option == "--bitmap") result.bitmap = value;
        else if (option == "--stats") result.stats = value;
        else if (option == "--live-pages") result.live = value;
        else {
            const U64 number = wasp_trace::parse_u64_span(value, 0, value.size(), "timestamp/progress");
            if (option == "--start-us") result.start = number;
            else if (option == "--cutoff-us") result.cutoff = number;
            else if (option == "--end-us") result.end = number;
            else if (option == "--progress-every-records") result.progress = number;
            else throw std::runtime_error("unknown option: " + option);
        }
    }
    if (result.trace.empty() || result.selection.empty() || result.bitmap.empty() || result.stats.empty() ||
        result.live.empty() || !(result.start < result.cutoff && result.cutoff < result.end))
        throw std::runtime_error("all paths and ordered half-open windows are required");
    return result;
}

void run(const Args& args) {
    wasp_trace::SegmentSelection selection(args.selection);
    wasp_trace::SparseBitmap bitmap(args.bitmap, selection.bitmap_pages);
    std::map<std::pair<U64, U64>, Counts> counts;
    for (const auto& volume : selection.volumes)
        for (const auto& segment : volume.second.bases) counts[{volume.first, segment.first}] = Counts{};
    wasp_trace::scan_global_trace(args.trace, args.progress, "frozen-segment-stats",
        [&](const wasp_trace::GlobalTraceRecord& record) {
            if (record.timestamp_us >= args.end) return false;
            if (record.timestamp_us < args.start) return true;
            if (!record.length_sectors || record.length_sectors - 1 > UINT64_MAX - record.lba_sectors)
                throw std::runtime_error("empty or overflowing trace request");
            const U64 final = record.lba_sectors + record.length_sectors - 1;
            if (record.lba_sectors / 2048 != final / 2048)
                throw std::runtime_error("request crosses the canonical 1MiB chunk");
            if (!selection.contains(record)) throw std::runtime_error("trace contains an unselected Segment");
            const auto& volume = selection.volumes.at(record.compact_volume_id);
            if (record.compact_volume_id >= (U64(1) << 24) || final / 8 >= volume.total_pages ||
                volume.total_pages > (U64(1) << 40)) throw std::runtime_error("invalid Volume/address geometry");
            const U64 index = (record.lba_sectors / 2048) % volume.segment_count;
            const U64 first = selection.bitmap_page(record, record.lba_sectors / 8);
            const U64 last = selection.bitmap_page(record, final / 8);
            Counts& item = counts.at({record.compact_volume_id, index});
            if (record.timestamp_us < args.cutoff) {
                item.live += bitmap.mark_range(first, last);
                item.prefix_pages += last - first + 1; ++item.prefix_requests;
            } else {
                if (bitmap.count_range(first, last) != last - first + 1)
                    throw std::runtime_error("post-freeze request touches a page absent from the prefix");
                item.post_pages += last - first + 1; ++item.post_requests;
            }
            return true;
        });
    std::ofstream output(args.stats.c_str());
    if (!output) throw std::runtime_error("cannot create Segment statistics");
    output << "# wasp-frozen-segment-stats-v1\ncompact_volume_id\tsegment_index\tfrozen_live_pages\t"
        "prefix_host_pages\tprefix_requests\tpost_host_pages\tpost_requests\n";
    for (const auto& item : counts) output << item.first.first << '\t' << item.first.second << '\t'
        << item.second.live << '\t' << item.second.prefix_pages << '\t' << item.second.prefix_requests
        << '\t' << item.second.post_pages << '\t' << item.second.post_requests << '\n';
    output.close(); if (!output) throw std::runtime_error("cannot finish Segment statistics");

    // Export all prefix pages, including cold pages never updated in the suffix.
    std::ofstream live(args.live.c_str(), std::ios::binary);
    if (!live) throw std::runtime_error("cannot create frozen live-page index");
    live << "# wasp-live-pages-v2 block_size_bytes=4096 record_bytes=16 encoding=native_u64_vba_length\n";
    U64 pending_start = 0, pending_length = 0, emitted = 0;
    const auto flush = [&]() {
        if (!pending_length) return;
        const U64 values[] = {pending_start, pending_length};
        live.write(reinterpret_cast<const char*>(values), sizeof(values));
        emitted += pending_length; pending_length = 0;
    };
    for (const auto& entry : selection.volumes) {
        const U64 id = entry.first;
        const auto& volume = entry.second;
        const U64 chunks = volume.total_pages / 256;
        for (U64 stripe = 0; stripe * volume.segment_count < chunks; ++stripe) {
            for (const auto& segment : volume.bases) {
                const U64 chunk = stripe * volume.segment_count + segment.first;
                if (chunk >= chunks) continue;
                const U64 first = segment.second + stripe * 256;
                bitmap.for_each_run(first, first + 255, [&](U64 start, U64 length) {
                    const U64 identity = (id << 40) + chunk * 256 + start - first;
                    if (pending_length && (pending_start + pending_length != identity || (pending_start >> 40) != id)) flush();
                    if (!pending_length) pending_start = identity;
                    pending_length += length;
                });
            }
        }
    }
    flush(); live.close(); if (!live) throw std::runtime_error("cannot finish frozen live-page index");
    U64 expected = 0; for (const auto& item : counts) expected += item.second.live;
    if (!expected || expected != emitted) throw std::runtime_error("frozen live-page export does not conserve pages");
    std::cerr << "[frozen-wss] frozen-segment-stats: " << counts.size() << " Segments, "
              << expected << " frozen pages, " << bitmap.bytes() << " bitmap bytes\n";
}
}
int main(int argc, char** argv) {
    try { run(parse(argc, argv)); return 0; }
    catch (const std::exception& error) { std::cerr << "frozen_segment_stats: " << error.what() << '\n'; return 2; }
}

#include "TurnoverInvalidationTimeline.hpp"

#include <set>

namespace wasp_features {
namespace {

const uint32_t UNKNOWN_BIRTH_SLOT = std::numeric_limits<uint32_t>::max();

struct TurnoverEvent {
    uint64_t lba_4k;
    uint64_t global_page_offset;
    uint32_t length_4k;
};

struct CohortCounts {
    uint64_t request_count;
    uint64_t born_pages;
    std::vector<uint64_t> invalidated;

    explicit CohortCounts(size_t ages = 0)
        : request_count(0), born_pages(0), invalidated(ages, 0) {}
};

struct SlotCounts {
    uint64_t pages;
    uint64_t request_count;
    uint64_t first_global_page;
    uint64_t last_global_page;
    uint64_t first_timestamp_us;
    uint64_t last_timestamp_us;
    bool observed;

    SlotCounts()
        : pages(0),
          request_count(0),
          first_global_page(0),
          last_global_page(0),
          first_timestamp_us(0),
          last_timestamp_us(0),
          observed(false) {}
};

struct PartitionResult {
    std::vector<SlotCounts> slots;
    uint64_t crossed_slot_requests;
    uint64_t output_rows;

    PartitionResult() : crossed_slot_requests(0), output_rows(0) {}
};

CohortCounts& cohort_for(
    std::map<uint32_t, CohortCounts>& cohorts,
    uint32_t slot,
    size_t ages) {
    std::map<uint32_t, CohortCounts>::iterator found = cohorts.find(slot);
    if (found == cohorts.end()) {
        found = cohorts.insert(std::make_pair(slot, CohortCounts(ages))).first;
    }
    return found->second;
}

double elapsed(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
}

uint64_t checked_u128(unsigned __int128 value, const char* label) {
    if (value > std::numeric_limits<uint64_t>::max()) {
        throw std::overflow_error(std::string("overflow in ") + label);
    }
    return static_cast<uint64_t>(value);
}

uint64_t slot_for_page(
    const TurnoverInvalidationTimelineConfig& config,
    uint64_t global_page) {
    const unsigned __int128 numerator =
        static_cast<unsigned __int128>(global_page) *
        config.slot_wss_denominator;
    const unsigned __int128 denominator =
        static_cast<unsigned __int128>(config.reference_wss_pages) *
        config.slot_wss_numerator;
    return checked_u128(numerator / denominator, "logical slot index");
}

uint64_t slot_boundary_page(
    const TurnoverInvalidationTimelineConfig& config,
    uint64_t boundary_slot) {
    const unsigned __int128 numerator =
        static_cast<unsigned __int128>(boundary_slot) *
        config.reference_wss_pages * config.slot_wss_numerator;
    const unsigned __int128 denominator = config.slot_wss_denominator;
    return checked_u128(
        (numerator + denominator - 1) / denominator,
        "logical slot boundary");
}

void write_le32(std::ostream& output, uint32_t value) {
    char bytes[4];
    for (size_t index = 0; index < 4; ++index) {
        bytes[index] = static_cast<char>((value >> (8 * index)) & 0xff);
    }
    output.write(bytes, sizeof(bytes));
}

void write_le64(std::ostream& output, uint64_t value) {
    char bytes[8];
    for (size_t index = 0; index < 8; ++index) {
        bytes[index] = static_cast<char>((value >> (8 * index)) & 0xff);
    }
    output.write(bytes, sizeof(bytes));
}

void observe_slot_extent(
    const TurnoverInvalidationTimelineConfig& config,
    const SpoolRecord& record,
    std::vector<SlotCounts>& slots,
    uint64_t& crossed_slot_requests) {
    const uint64_t begin = record.global_page_offset;
    const uint64_t end = checked_add(begin, record.length_4k, "global extent end");
    const uint64_t first_slot = slot_for_page(config, begin);
    const uint64_t last_slot = slot_for_page(config, end - 1);
    if (last_slot >= slots.size()) {
        throw std::runtime_error("logical slot exceeds precomputed count");
    }
    if (first_slot != last_slot) {
        ++crossed_slot_requests;
    }
    slots[static_cast<size_t>(first_slot)].request_count = checked_add(
        slots[static_cast<size_t>(first_slot)].request_count,
        1,
        "slot request count");
    uint64_t cursor = begin;
    while (cursor < end) {
        const uint64_t slot = slot_for_page(config, cursor);
        const uint64_t boundary = slot_boundary_page(config, slot + 1);
        const uint64_t chunk_end = std::min(end, boundary);
        if (chunk_end <= cursor) {
            throw std::runtime_error("logical slot boundary did not advance");
        }
        SlotCounts& count = slots[static_cast<size_t>(slot)];
        const uint64_t pages = chunk_end - cursor;
        count.pages = checked_add(count.pages, pages, "slot page count");
        if (!count.observed || cursor < count.first_global_page) {
            count.first_global_page = cursor;
            count.first_timestamp_us = static_cast<uint64_t>(record.timestamp_us);
        }
        if (!count.observed || chunk_end - 1 > count.last_global_page) {
            count.last_global_page = chunk_end - 1;
            count.last_timestamp_us = static_cast<uint64_t>(record.timestamp_us);
        }
        count.observed = true;
        cursor = chunk_end;
    }
}

void merge_slot(SlotCounts& target, const SlotCounts& source) {
    if (!source.observed) return;
    target.pages = checked_add(target.pages, source.pages, "merged slot pages");
    target.request_count = checked_add(
        target.request_count,
        source.request_count,
        "merged slot requests");
    if (!target.observed || source.first_global_page < target.first_global_page) {
        target.first_global_page = source.first_global_page;
        target.first_timestamp_us = source.first_timestamp_us;
    }
    if (!target.observed || source.last_global_page > target.last_global_page) {
        target.last_global_page = source.last_global_page;
        target.last_timestamp_us = source.last_timestamp_us;
    }
    target.observed = true;
}

void process_partition(
    const TurnoverInvalidationTimelineConfig& config,
    const Catalog& catalog,
    size_t partition_index,
    size_t slot_count,
    PartitionResult& result) {
    std::map<uint32_t, std::vector<TurnoverEvent> > events;
    result.slots.assign(slot_count, SlotCounts());
    BufferedSpoolReader input(spool_path(config, partition_index));
    SpoolRecord record;
    while (input.next(record)) {
        if (
            record.segment_ordinal >= catalog.segments.size() ||
            record.segment_ordinal % config.partition_count != partition_index
        ) {
            throw std::runtime_error("invalid turnover spool ordinal");
        }
        events[record.segment_ordinal].push_back(TurnoverEvent{
            record.lba_4k,
            record.global_page_offset,
            record.length_4k});
        observe_slot_extent(
            config,
            record,
            result.slots,
            result.crossed_slot_requests);
    }

    const std::string output_path = spool_path(config, partition_index) + ".cohorts";
    std::ofstream output(output_path.c_str(), std::ios::binary);
    if (!output) {
        throw std::runtime_error("cannot create turnover partition output");
    }
    for (std::map<uint32_t, std::vector<TurnoverEvent> >::iterator entry =
             events.begin();
         entry != events.end();
         ++entry) {
        const uint32_t ordinal = entry->first;
        std::vector<uint32_t> current_birth(
            static_cast<size_t>(catalog.segments[ordinal].local_capacity_pages),
            UNKNOWN_BIRTH_SLOT);
        std::map<uint32_t, CohortCounts> cohorts;
        uint64_t previous_offset = 0;
        bool have_previous = false;
        const std::vector<TurnoverEvent>& segment_events = entry->second;
        for (size_t event_index = 0;
             event_index < segment_events.size();
             ++event_index) {
            const TurnoverEvent& event = segment_events[event_index];
            if (have_previous && event.global_page_offset <= previous_offset) {
                throw std::runtime_error(
                    "Segment turnover events are not in global write order");
            }
            previous_offset = event.global_page_offset;
            have_previous = true;
            const uint64_t request_slot64 = slot_for_page(
                config,
                event.global_page_offset);
            if (request_slot64 > std::numeric_limits<uint32_t>::max()) {
                throw std::runtime_error("logical birth slot exceeds uint32");
            }
            const uint32_t request_slot = static_cast<uint32_t>(request_slot64);
            CohortCounts& request_cohort = cohort_for(
                cohorts,
                request_slot,
                static_cast<size_t>(config.max_age_slots));
            request_cohort.request_count = checked_add(
                request_cohort.request_count,
                1,
                "cohort request count");
            for (uint64_t page_offset = 0;
                 page_offset < event.length_4k;
                 ++page_offset) {
                const uint64_t page = event.lba_4k + page_offset;
                const uint64_t global_page = event.global_page_offset + page_offset;
                const uint64_t birth_slot64 = slot_for_page(config, global_page);
                if (birth_slot64 > std::numeric_limits<uint32_t>::max()) {
                    throw std::runtime_error("logical birth slot exceeds uint32");
                }
                const uint32_t birth_slot = static_cast<uint32_t>(birth_slot64);
                CohortCounts& birth_cohort = cohort_for(
                    cohorts,
                    birth_slot,
                    static_cast<size_t>(config.max_age_slots));
                birth_cohort.born_pages = checked_add(
                    birth_cohort.born_pages,
                    1,
                    "cohort born pages");
                const uint32_t previous_birth = current_birth[static_cast<size_t>(page)];
                if (previous_birth != UNKNOWN_BIRTH_SLOT) {
                    if (birth_slot < previous_birth) {
                        throw std::runtime_error("logical page birth regressed");
                    }
                    const uint64_t age =
                        static_cast<uint64_t>(birth_slot - previous_birth);
                    if (age < config.max_age_slots) {
                        CohortCounts& previous_cohort = cohorts.find(previous_birth)->second;
                        previous_cohort.invalidated[static_cast<size_t>(age)] = checked_add(
                            previous_cohort.invalidated[static_cast<size_t>(age)],
                            1,
                            "cohort invalidation count");
                    }
                }
                current_birth[static_cast<size_t>(page)] = birth_slot;
            }
        }
        for (std::map<uint32_t, CohortCounts>::const_iterator cohort =
                 cohorts.begin();
             cohort != cohorts.end();
             ++cohort) {
            if (cohort->second.born_pages == 0) continue;
            write_le32(output, ordinal);
            write_le32(output, cohort->first);
            write_le64(output, cohort->second.request_count);
            write_le64(output, cohort->second.born_pages);
            for (size_t age = 0;
                 age < cohort->second.invalidated.size();
                 ++age) {
                write_le64(output, cohort->second.invalidated[age]);
            }
            ++result.output_rows;
        }
        std::vector<TurnoverEvent>().swap(entry->second);
    }
    output.close();
    if (!output) {
        throw std::runtime_error("cannot finish turnover partition output");
    }
}

}  // namespace

void build_turnover_invalidation_timeline(
    const TurnoverInvalidationTimelineConfig& config) {
    if (
        config.trace_path.empty() ||
        config.catalog_path.empty() ||
        config.spool_dir.empty() ||
        config.output_path.empty() ||
        config.slots_path.empty() ||
        config.stats_path.empty() ||
        config.analysis_start_us < 0 ||
        config.analysis_end_us <= config.analysis_start_us ||
        !config.reference_wss_pages ||
        !config.slot_wss_numerator ||
        !config.slot_wss_denominator ||
        !config.max_age_slots ||
        !config.partition_count ||
        !config.buffer_records ||
        !config.jobs ||
        !config.max_partition_bytes
    ) {
        throw std::runtime_error("turnover timeline settings are incomplete");
    }
    const std::chrono::steady_clock::time_point started =
        std::chrono::steady_clock::now();
    const Catalog catalog = read_catalog(config.catalog_path);
    const SpoolStats spool = spool_global_trace(config, catalog);
    const double spool_seconds = elapsed(started);
    if (!spool.pages) {
        throw std::runtime_error("turnover timeline has no accepted host pages");
    }
    const uint64_t slot_count64 = checked_add(
        slot_for_page(config, spool.pages - 1),
        1,
        "logical slot count");
    if (slot_count64 > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("logical slot count exceeds addressable memory");
    }
    const size_t slot_count = static_cast<size_t>(slot_count64);

    std::vector<std::pair<uint64_t, size_t> > work;
    for (size_t partition = 0;
         partition < spool.created.size();
         ++partition) {
        if (!spool.created[partition]) continue;
        const uint64_t bytes = file_size(spool_path(config, partition));
        if (bytes > config.max_partition_bytes) {
            throw std::runtime_error(
                "turnover extent partition exceeds byte budget; increase partitions");
        }
        work.push_back(std::make_pair(bytes, partition));
    }
    std::sort(work.rbegin(), work.rend());
    std::vector<PartitionResult> partition_results(config.partition_count);
    std::atomic<size_t> next(0), done(0);
    std::atomic<bool> failed(false);
    std::exception_ptr error;
    std::mutex lock;
    std::vector<std::thread> workers;
    const size_t jobs = std::min<size_t>(config.jobs, work.size());
    for (size_t job = 0; job < jobs; ++job) {
        workers.push_back(std::thread([&]() {
            try {
                while (!failed) {
                    const size_t index = next.fetch_add(1);
                    if (index >= work.size()) break;
                    const size_t partition = work[index].second;
                    process_partition(
                        config,
                        catalog,
                        partition,
                        slot_count,
                        partition_results[partition]);
                    std::lock_guard<std::mutex> guard(lock);
                    std::cerr << "[turnover-native] completed_partitions="
                              << ++done << '/' << work.size()
                              << " elapsed_seconds=" << elapsed(started) << '\n';
                }
            } catch (...) {
                std::lock_guard<std::mutex> guard(lock);
                failed = true;
                if (!error) error = std::current_exception();
            }
        }));
    }
    for (size_t job = 0; job < workers.size(); ++job) {
        workers[job].join();
    }
    if (error) std::rethrow_exception(error);

    std::ofstream output(config.output_path.c_str(), std::ios::binary);
    if (!output) throw std::runtime_error("cannot create turnover timeline");
    uint64_t output_rows = 0;
    uint64_t crossed_slot_requests = 0;
    std::vector<SlotCounts> slots(slot_count);
    for (size_t partition = 0;
         partition < spool.created.size();
         ++partition) {
        if (!spool.created[partition]) continue;
        const std::string part_output =
            spool_path(config, partition) + ".cohorts";
        std::ifstream input(part_output.c_str(), std::ios::binary);
        if (!input) {
            throw std::runtime_error("missing turnover partition output");
        }
        output << input.rdbuf();
        if (!output) {
            throw std::runtime_error("turnover timeline merge failed");
        }
        output_rows = checked_add(
            output_rows,
            partition_results[partition].output_rows,
            "turnover output rows");
        crossed_slot_requests = checked_add(
            crossed_slot_requests,
            partition_results[partition].crossed_slot_requests,
            "cross-slot requests");
        for (size_t slot = 0; slot < slot_count; ++slot) {
            merge_slot(slots[slot], partition_results[partition].slots[slot]);
        }
        input.close();
        if (
            std::remove(part_output.c_str()) ||
            std::remove(spool_path(config, partition).c_str())
        ) {
            throw std::runtime_error(
                "cannot remove completed turnover partition temporary files");
        }
    }
    output.close();
    if (!output) throw std::runtime_error("turnover timeline close failed");

    std::ofstream slot_output(config.slots_path.c_str());
    if (!slot_output) throw std::runtime_error("cannot create turnover slot table");
    slot_output
        << "slot\tnominal_start_page\tnominal_end_page\tpages\trequest_count"
        << "\tfirst_timestamp_us\tlast_timestamp_us\tcomplete\n";
    uint64_t complete_slots = 0;
    uint64_t slot_page_sum = 0;
    uint64_t slot_request_sum = 0;
    for (size_t slot = 0; slot < slots.size(); ++slot) {
        const uint64_t nominal_start = slot_boundary_page(config, slot);
        const uint64_t nominal_end = slot_boundary_page(config, slot + 1);
        const uint64_t expected = nominal_end - nominal_start;
        const bool complete = slots[slot].observed && slots[slot].pages == expected;
        if (complete && complete_slots == slot) ++complete_slots;
        slot_page_sum = checked_add(
            slot_page_sum,
            slots[slot].pages,
            "slot table page sum");
        slot_request_sum = checked_add(
            slot_request_sum,
            slots[slot].request_count,
            "slot table request sum");
        slot_output << slot << '\t' << nominal_start << '\t' << nominal_end
                    << '\t' << slots[slot].pages
                    << '\t' << slots[slot].request_count
                    << '\t' << slots[slot].first_timestamp_us
                    << '\t' << slots[slot].last_timestamp_us
                    << '\t' << (complete ? 1 : 0) << '\n';
    }
    slot_output.close();
    if (!slot_output) throw std::runtime_error("cannot finish turnover slot table");
    if (slot_page_sum != spool.pages || slot_request_sum != spool.records) {
        throw std::runtime_error("turnover slot accounting failed");
    }

    uint64_t peak_rss = 0;
#if WASP_UID_HAS_RLIMIT
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        peak_rss = usage.ru_maxrss;
#ifndef __APPLE__
        peak_rss *= 1024;
#endif
    }
#endif
    const uint64_t row_bytes = checked_add(
        24,
        checked_mul(config.max_age_slots, 8, "turnover row bytes"),
        "turnover row bytes");
    std::ofstream stats(config.stats_path.c_str());
    stats << "{\n"
          << "  \"global_trace_passes\": 1,\n"
          << "  \"partition_scientific_passes\": 1,\n"
          << "  \"version_trackers_per_segment\": 1,\n"
          << "  \"processed_trace_records\": " << spool.records << ",\n"
          << "  \"touched_page_events\": " << spool.pages << ",\n"
          << "  \"skipped_capacity_records\": "
          << spool.skipped_capacity_exceeded_records << ",\n"
          << "  \"skipped_capacity_pages\": "
          << spool.skipped_capacity_exceeded_pages << ",\n"
          << "  \"catalog_segments\": " << catalog.segments.size() << ",\n"
          << "  \"reference_wss_pages\": " << config.reference_wss_pages << ",\n"
          << "  \"slot_wss_numerator\": " << config.slot_wss_numerator << ",\n"
          << "  \"slot_wss_denominator\": " << config.slot_wss_denominator << ",\n"
          << "  \"slot_count\": " << slot_count << ",\n"
          << "  \"complete_slot_count\": " << complete_slots << ",\n"
          << "  \"max_age_slots\": " << config.max_age_slots << ",\n"
          << "  \"crossed_slot_requests\": " << crossed_slot_requests << ",\n"
          << "  \"cohort_rows\": " << output_rows << ",\n"
          << "  \"cohort_record_bytes\": " << row_bytes << ",\n"
          << "  \"workers\": " << jobs << ",\n"
          << "  \"peak_rss_bytes\": " << peak_rss << ",\n"
          << "  \"spool_seconds\": " << spool_seconds << ",\n"
          << "  \"total_seconds\": " << elapsed(started) << "\n"
          << "}\n";
    stats.close();
    if (!stats) throw std::runtime_error("cannot finish turnover statistics");
}

}  // namespace wasp_features

#include "TurnoverInvalidationTimeline.hpp"

int main(int argc, char** argv) {
    try {
        wasp_features::TurnoverInvalidationTimelineConfig config;
        for (int index = 1; index < argc; ++index) {
            const std::string key(argv[index]);
            if (key == "--help") {
                std::cout
                    << "turnover_invalidation_timeline --trace PATH --catalog PATH "
                    << "--spool-dir DIR --output PATH --slots PATH --stats PATH "
                    << "--start-us N --end-us N --reference-wss-pages N "
                    << "--slot-wss-numerator N --slot-wss-denominator N "
                    << "--max-age-slots N --partitions N --jobs N "
                    << "--buffer-records N --max-partition-bytes N "
                    << "--progress-every-records N [--allow-covered-eof]\n";
                return 0;
            }
            if (key == "--allow-covered-eof") {
                config.allow_covered_eof = true;
                continue;
            }
            if (++index >= argc) {
                throw std::runtime_error("missing argument value: " + key);
            }
            const std::string value(argv[index]);
            if (key == "--trace") config.trace_path = value;
            else if (key == "--catalog") config.catalog_path = value;
            else if (key == "--spool-dir") config.spool_dir = value;
            else if (key == "--output") config.output_path = value;
            else if (key == "--slots") config.slots_path = value;
            else if (key == "--stats") config.stats_path = value;
            else {
                const uint64_t number = wasp_features::parse_u64(value, key);
                if (key == "--start-us") config.analysis_start_us = number;
                else if (key == "--end-us") config.analysis_end_us = number;
                else if (key == "--reference-wss-pages") {
                    config.reference_wss_pages = number;
                } else if (key == "--slot-wss-numerator") {
                    config.slot_wss_numerator = number;
                } else if (key == "--slot-wss-denominator") {
                    config.slot_wss_denominator = number;
                } else if (key == "--max-age-slots") {
                    config.max_age_slots = number;
                } else if (key == "--partitions") {
                    config.partition_count = number;
                } else if (key == "--jobs") config.jobs = number;
                else if (key == "--buffer-records") {
                    config.buffer_records = number;
                } else if (key == "--max-partition-bytes") {
                    config.max_partition_bytes = number;
                } else if (key == "--progress-every-records") {
                    config.progress_every_records = number;
                } else {
                    throw std::runtime_error("unknown argument: " + key);
                }
            }
        }
        wasp_features::build_turnover_invalidation_timeline(config);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}

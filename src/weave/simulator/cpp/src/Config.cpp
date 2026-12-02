#include "Simulator.hpp"

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace wasp {

SegmentMeta::SegmentMeta()
    : used_blocks(0),
      valid_blocks(0),
      invalid_blocks(0),
      sealed_position(INVALID_SEGMENT),
      dirty_position(INVALID_SEGMENT),
      open_slot(INVALID_SLOT),
      seal_timestamp(std::numeric_limits<uint64_t>::max()),
      creation_timestamp(std::numeric_limits<uint64_t>::max()),
      state(SegmentState::FREE),
      class_id(0) {}

BasicBlockInfo::BasicBlockInfo() : pba(INVALID_PBA) {}

SepBITBlockInfo::SepBITBlockInfo()
    : pba(INVALID_PBA),
      last_user_write_timestamp(std::numeric_limits<uint64_t>::max()) {}

AdaptiveBlockInfo::AdaptiveBlockInfo() : pba(INVALID_PBA), policy_state() {}

Config::Config()
    : placement(PlacementKind::ROUND_ROBIN),
      gc(GCKind::COST_BENEFIT),
      segment_size(1024),
      open_segments(4),
      max_open_segments(0),
      open_segments_set(false),
      ssd_capacity(1024ULL * 1024ULL),
      block_size(4096),
      vba_estimate(0),
      gc_trigger_segments(0),
      debug(false),
      check_invariants(false),
      replay_manifest(),
      event_files(),
      checkpoint_in(),
      checkpoint_inspect(),
      checkpoint_extract(),
      live_segment_selection(),
      selected_live_pages_out(),
      checkpoint_out(),
      discard_final_state(false),
      live_pages_out(),
      live_counts_layout(),
      live_counts_out(),
      gc_mechanism_labels(),
      gc_mechanism_out(),
      gc_exposure_out(),
      adaptive_mechanism_out(),
      prefill_event_files(),
      prefill_online_events(false),
      measurement_start_host_pages(0),
      measurement_start_host_pages_set(false),
      policy_config() {}

namespace {

std::string normalize_name(std::string value) {
    std::replace(value.begin(), value.end(), '-', '_');
    return value;
}

uint64_t parse_u64_argument(const std::string& name, const char* value) {
    std::string text(value);
    if (text.empty() || text[0] == '-') {
        throw std::invalid_argument(
            "Argument " + name + " is not a valid nonnegative integer: " + text);
    }
    size_t parsed = 0;
    uint64_t result = 0;
    try {
        result = std::stoull(text, &parsed);
    } catch (const std::exception&) {
        throw std::invalid_argument("Argument " + name + " is not a valid nonnegative integer: " + text);
    }
    if (parsed != text.size()) {
        throw std::invalid_argument("Argument " + name + " is not a valid nonnegative integer: " + text);
    }
    return result;
}

void print_usage(const char* program) {
    std::cerr
        << "Usage: " << program
        << " (--replay-manifest PATH | --event-file PATH | "
        << "--inspect-checkpoint PATH | --extract-checkpoint PATH) [options]\n"
        << "Options:\n"
        << "  --replay-manifest PATH\n"
        << "  --event-file PATH\n"
        << "  --checkpoint-in PATH (event mode only)\n"
        << "  --inspect-checkpoint PATH (read-only inspection mode)\n"
        << "  --extract-checkpoint PATH (selective live-page extraction mode)\n"
        << "  --live-segment-selection PATH (selective extraction mode)\n"
        << "  --selected-live-pages-out PATH (selective extraction mode)\n"
        << "  --checkpoint-out PATH (event mode only)\n"
        << "  --discard-final-state (one-shot event mode; no checkpoint)\n"
        << "  --live-pages-out PATH (event/inspection mode)\n"
        << "  --live-counts-layout PATH (event/inspection mode)\n"
        << "  --live-counts-out PATH (event/inspection mode)\n"
        << "  --gc-mechanism-labels PATH (optional single-stage event diagnostic)\n"
        << "  --gc-mechanism-out PATH (optional single-stage event diagnostic)\n"
        << "  --gc-exposure-out PATH (optional fresh W/D replay; rejects M)\n"
        << "  --ru-clock-file PATH --ru-samples-file PATH --ru-diagnostics-prefix PATH\n"
        << "    (optional read-only dual-clock RU observer; fresh prefilled SepBIT/SepGC W replay)\n"
        << "  --adaptive-mechanism-out PATH (optional MINOS group diagnostic)\n"
        << "  --prefill-event-file PATH (repeatable; host writes whose address "
           "union forms the initial valid set)\n"
        << "  --prefill-online-events (allow W/M/D after event prefill; "
           "W may introduce new addresses)\n"
        << "  --measurement-start-host-pages N (event-mode phase boundary)\n"
        << "  --internal-placement round_robin|hash_based|sepgc|sepbit|minos\n"
        << "  --gc-policy greedy|fifo|cost_benefit|native\n"
        << "  --segment-size-blocks BLOCKS\n"
        << "  --open-segments N (sepgc requires 2; sepbit requires 6)\n"
        << "  --max-open-segments N (MINOS 6)\n"
        << "  --physical-capacity-blocks BLOCKS\n"
        << "  --logical-block-size-bytes 4096\n"
        << "  --vba-estimate N\n"
        << "  --gc-trigger-free-segments N\n"
        << "  --policy-config PATH (adaptive policy manifest)\n"
        << "  --check-invariants\n"
        << "  --debug\n";
}

}  // namespace

Config parse_arguments(int argc, char* argv[]) {
    Config config;
    for (int index = 1; index < argc; ++index) {
        const std::string arg(argv[index]);
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        }
        if (index + 1 < argc && arg == "--replay-manifest") {
            config.replay_manifest = argv[++index];
            if (config.replay_manifest.empty()) {
                throw std::invalid_argument(
                    "--replay-manifest must not be empty");
            }
        } else if (index + 1 < argc && arg == "--event-file") {
            config.event_files.push_back(argv[++index]);
            if (config.event_files.back().empty()) {
                throw std::invalid_argument("--event-file must not be empty");
            }
        } else if (index + 1 < argc && arg == "--checkpoint-in") {
            config.checkpoint_in = argv[++index];
            if (config.checkpoint_in.empty()) {
                throw std::invalid_argument("--checkpoint-in must not be empty");
            }
        } else if (index + 1 < argc && arg == "--inspect-checkpoint") {
            config.checkpoint_inspect = argv[++index];
            if (config.checkpoint_inspect.empty()) {
                throw std::invalid_argument("--inspect-checkpoint must not be empty");
            }
        } else if (index + 1 < argc && arg == "--extract-checkpoint") {
            config.checkpoint_extract = argv[++index];
            if (config.checkpoint_extract.empty()) {
                throw std::invalid_argument("--extract-checkpoint must not be empty");
            }
        } else if (index + 1 < argc && arg == "--live-segment-selection") {
            config.live_segment_selection = argv[++index];
            if (config.live_segment_selection.empty()) {
                throw std::invalid_argument(
                    "--live-segment-selection must not be empty");
            }
        } else if (index + 1 < argc && arg == "--selected-live-pages-out") {
            config.selected_live_pages_out = argv[++index];
            if (config.selected_live_pages_out.empty()) {
                throw std::invalid_argument(
                    "--selected-live-pages-out must not be empty");
            }
        } else if (index + 1 < argc && arg == "--checkpoint-out") {
            config.checkpoint_out = argv[++index];
            if (config.checkpoint_out.empty()) {
                throw std::invalid_argument("--checkpoint-out must not be empty");
            }
        } else if (arg == "--discard-final-state") {
            config.discard_final_state = true;
        } else if (index + 1 < argc && arg == "--live-pages-out") {
            config.live_pages_out = argv[++index];
            if (config.live_pages_out.empty()) {
                throw std::invalid_argument("--live-pages-out must not be empty");
            }
        } else if (index + 1 < argc && arg == "--live-counts-layout") {
            config.live_counts_layout = argv[++index];
            if (config.live_counts_layout.empty()) {
                throw std::invalid_argument("--live-counts-layout must not be empty");
            }
        } else if (index + 1 < argc && arg == "--live-counts-out") {
            config.live_counts_out = argv[++index];
            if (config.live_counts_out.empty()) {
                throw std::invalid_argument("--live-counts-out must not be empty");
            }
        } else if (index + 1 < argc && arg == "--gc-mechanism-labels") {
            config.gc_mechanism_labels = argv[++index];
            if (config.gc_mechanism_labels.empty()) {
                throw std::invalid_argument("--gc-mechanism-labels must not be empty");
            }
        } else if (index + 1 < argc && arg == "--gc-mechanism-out") {
            config.gc_mechanism_out = argv[++index];
            if (config.gc_mechanism_out.empty()) {
                throw std::invalid_argument("--gc-mechanism-out must not be empty");
            }
        } else if (index + 1 < argc && arg == "--ru-clock-file") {
            config.ru_clock_file = argv[++index];
        } else if (index + 1 < argc && arg == "--ru-samples-file") {
            config.ru_samples_file = argv[++index];
        } else if (index + 1 < argc && arg == "--ru-diagnostics-prefix") {
            config.ru_diagnostics_prefix = argv[++index];
        } else if (index + 1 < argc && arg == "--gc-exposure-out") {
            config.gc_exposure_out = argv[++index];
            if (config.gc_exposure_out.empty()) {
                throw std::invalid_argument("--gc-exposure-out must not be empty");
            }
        } else if (index + 1 < argc && arg == "--adaptive-mechanism-out") {
            config.adaptive_mechanism_out = argv[++index];
            if (config.adaptive_mechanism_out.empty()) {
                throw std::invalid_argument("--adaptive-mechanism-out must not be empty");
            }
        } else if (index + 1 < argc && arg == "--prefill-event-file") {
            config.prefill_event_files.push_back(argv[++index]);
            if (config.prefill_event_files.back().empty()) {
                throw std::invalid_argument("--prefill-event-file must not be empty");
            }
        } else if (arg == "--prefill-online-events") {
            config.prefill_online_events = true;
        } else if (index + 1 < argc && arg == "--measurement-start-host-pages") {
            config.measurement_start_host_pages =
                parse_u64_argument(arg, argv[++index]);
            config.measurement_start_host_pages_set = true;
        } else if (index + 1 < argc && arg == "--policy-config") {
            config.policy_config = argv[++index];
            if (config.policy_config.empty()) {
                throw std::invalid_argument("--policy-config must not be empty");
            }
        } else if (index + 1 < argc && arg == "--internal-placement") {
            const std::string value = normalize_name(argv[++index]);
            if (value == "round_robin") {
                config.placement = PlacementKind::ROUND_ROBIN;
            } else if (value == "hash_based") {
                config.placement = PlacementKind::HASH_BASED;
            } else if (value == "sepgc" || value == "sep_gc") {
                config.placement = PlacementKind::SEPGC;
            } else if (value == "sepbit") {
                config.placement = PlacementKind::SEPBIT;
            } else if (value == "minos") {
                config.placement = PlacementKind::MINOS;
            } else {
                throw std::invalid_argument(
                    "Unknown internal placement: " + value);
            }
        } else if (index + 1 < argc && arg == "--gc-policy") {
            const std::string value = normalize_name(argv[++index]);
            if (value == "greedy") {
                config.gc = GCKind::GREEDY;
            } else if (value == "fifo") {
                config.gc = GCKind::FIFO;
            } else if (value == "cost_benefit") {
                config.gc = GCKind::COST_BENEFIT;
            } else if (value == "native") {
                config.gc = GCKind::NATIVE;
            } else {
                throw std::invalid_argument("Unknown GC policy: " + value);
            }
        } else if (index + 1 < argc && arg == "--segment-size-blocks") {
            const uint64_t value = parse_u64_argument(arg, argv[++index]);
            if (value == 0 || value >= std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument(
                    arg + " exceeds the uint32 range");
            }
            config.segment_size = static_cast<uint32_t>(value);
        } else if (index + 1 < argc && arg == "--open-segments") {
            const uint64_t value = parse_u64_argument(arg, argv[++index]);
            if (value == 0 || value > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument("--open-segments is outside the valid range");
            }
            config.open_segments = static_cast<uint32_t>(value);
            config.open_segments_set = true;
        } else if (index + 1 < argc && arg == "--max-open-segments") {
            const uint64_t value = parse_u64_argument(arg, argv[++index]);
            if (value < 2 || value > 13) {
                throw std::invalid_argument("--max-open-segments must be in [2, 13]");
            }
            config.max_open_segments = static_cast<uint32_t>(value);
        } else if (index + 1 < argc && arg == "--physical-capacity-blocks") {
            config.ssd_capacity = parse_u64_argument(arg, argv[++index]);
        } else if (index + 1 < argc && arg == "--logical-block-size-bytes") {
            const uint64_t value = parse_u64_argument(arg, argv[++index]);
            if (value > std::numeric_limits<uint32_t>::max()) {
                throw std::invalid_argument(
                    "--logical-block-size-bytes exceeds the uint32 range");
            }
            config.block_size = static_cast<uint32_t>(value);
        } else if (index + 1 < argc && arg == "--vba-estimate") {
            config.vba_estimate = parse_u64_argument(arg, argv[++index]);
        } else if (index + 1 < argc && arg == "--gc-trigger-free-segments") {
            config.gc_trigger_segments =
                parse_u64_argument(arg, argv[++index]);
            if (config.gc_trigger_segments == 0) {
                throw std::invalid_argument(
                    "--gc-trigger-free-segments must be positive");
            }
        } else if (arg == "--check-invariants") {
            config.check_invariants = true;
        } else if (arg == "--debug") {
            config.debug = true;
            config.check_invariants = true;
        } else {
            throw std::invalid_argument("Unknown argument or missing value: " + arg);
        }
    }
    const bool replay_mode = !config.replay_manifest.empty();
    const bool event_mode = !config.event_files.empty();
    const bool inspection_mode = !config.checkpoint_inspect.empty();
    const bool extraction_mode = !config.checkpoint_extract.empty();
    if (static_cast<unsigned int>(replay_mode) +
        static_cast<unsigned int>(event_mode) +
        static_cast<unsigned int>(inspection_mode) +
        static_cast<unsigned int>(extraction_mode) != 1) {
        throw std::invalid_argument(
            "exactly one input mode is required");
    }
    if (config.discard_final_state && !event_mode) {
        throw std::invalid_argument(
            "--discard-final-state requires event mode");
    }
    if (replay_mode &&
        (!config.checkpoint_in.empty() || !config.checkpoint_out.empty() || !config.live_pages_out.empty() || !config.live_counts_layout.empty() || !config.live_counts_out.empty())) {
        throw std::invalid_argument(
            "checkpoint/live-page options require event/inspection mode");
    }
    if (event_mode && config.checkpoint_out.empty() && !config.discard_final_state) {
        throw std::invalid_argument(
            "--event-file requires --checkpoint-out or --discard-final-state");
    }
    if (!config.checkpoint_out.empty() && config.discard_final_state) {
        throw std::invalid_argument(
            "--checkpoint-out and --discard-final-state are mutually exclusive");
    }
    if (config.discard_final_state &&
        (!config.live_pages_out.empty() || !config.live_counts_layout.empty() || !config.live_counts_out.empty())) {
        throw std::invalid_argument(
            "--discard-final-state cannot write checkpoint-derived live outputs");
    }
    if (inspection_mode && !config.checkpoint_in.empty()) {
        throw std::invalid_argument(
            "--inspect-checkpoint and --checkpoint-in are mutually exclusive");
    }
    if (inspection_mode && !config.checkpoint_out.empty()) {
        throw std::invalid_argument(
            "inspection mode cannot write a checkpoint");
    }
    if (extraction_mode && (config.live_segment_selection.empty() || config.selected_live_pages_out.empty())) {
        throw std::invalid_argument(
            "selective extraction requires --live-segment-selection and "
            "--selected-live-pages-out");
    }
    if (!extraction_mode &&
        (!config.live_segment_selection.empty() || !config.selected_live_pages_out.empty())) {
        throw std::invalid_argument(
            "selective extraction outputs require --extract-checkpoint");
    }
    if (extraction_mode &&
        (!config.checkpoint_in.empty() || !config.checkpoint_out.empty() || !config.live_pages_out.empty() || !config.live_counts_layout.empty() || !config.live_counts_out.empty())) {
        throw std::invalid_argument(
            "selective extraction cannot use event/inspection outputs");
    }
    if (inspection_mode && config.live_pages_out.empty() && config.live_counts_out.empty()) {
        throw std::invalid_argument(
            "inspection mode requires a live-page or live-count output");
    }
    if (config.live_counts_layout.empty() != config.live_counts_out.empty()) {
        throw std::invalid_argument(
            "--live-counts-layout and --live-counts-out must be supplied together");
    }
    if (config.gc_mechanism_labels.empty() != config.gc_mechanism_out.empty()) {
        throw std::invalid_argument(
            "--gc-mechanism-labels and --gc-mechanism-out must be supplied together");
    }

    const bool adaptive = config.placement == PlacementKind::MINOS;
    if (adaptive) {
        const uint32_t required_frontiers = 6U;
        const char* policy_name = "MINOS";
        if (config.max_open_segments != required_frontiers) {
            throw std::invalid_argument(
                std::string(policy_name) +
                " requires --max-open-segments=" +
                std::to_string(required_frontiers));
        }
        if (config.policy_config.empty()) {
            throw std::invalid_argument(
                "adaptive placement requires --policy-config");
        }
        if (config.open_segments_set) {
            throw std::invalid_argument(
                "adaptive placement uses --max-open-segments; "
                "--open-segments retains fixed-policy semantics");
        }
        if (config.gc != GCKind::NATIVE) {
            throw std::invalid_argument(
                "adaptive placement requires --gc-policy native");
        }

    } else {
        if (!config.policy_config.empty()) {
            throw std::invalid_argument(
                "adaptive policy paths require --internal-placement minos");
        }

        if (config.max_open_segments != 0) {
            throw std::invalid_argument(
                "--max-open-segments requires --internal-placement minos");
        }
        if (config.gc == GCKind::NATIVE) {
            throw std::invalid_argument(
                "--gc-policy native requires --internal-placement minos");
        }
    }
    if (!config.prefill_event_files.empty()) {
        if (!event_mode || !config.checkpoint_in.empty()) {
            throw std::invalid_argument(
                "--prefill-event-file requires a fresh event replay");
        }
        if (!config.measurement_start_host_pages_set) {
            throw std::invalid_argument(
                "--prefill-event-file requires --measurement-start-host-pages");
        }
    } else if (config.measurement_start_host_pages_set) {
        throw std::invalid_argument(
            "--measurement-start-host-pages requires --prefill-event-file");
    }
    if (config.prefill_online_events) {
        if (config.prefill_event_files.empty()) {
            throw std::invalid_argument(
                "--prefill-online-events requires --prefill-event-file");
        }

    }
    if (!config.gc_mechanism_labels.empty()) {
        if (!event_mode || !config.checkpoint_in.empty()) {
            throw std::invalid_argument(
                "GC mechanism diagnostics require an empty-start event replay");
        }
        // Victim classes come from the segment's class id, which the adaptive
        // policies populate from their runtime group, so the per-class and
        // per-label decomposition applies to them as well.
        if (config.placement != PlacementKind::SEPGC &&
            config.placement != PlacementKind::SEPBIT &&
            config.placement != PlacementKind::MINOS) {
            throw std::invalid_argument(
                "GC mechanism diagnostics require SepGC, SepBIT, MINOS");
        }
    }
    if (!config.adaptive_mechanism_out.empty()) {
        if (!event_mode || !config.checkpoint_in.empty()) {
            throw std::invalid_argument(
                "adaptive mechanism diagnostics require an empty-start event replay");
        }
        if (config.placement != PlacementKind::MINOS) {
            throw std::invalid_argument(
                "adaptive mechanism diagnostics require MINOS");
        }
    }
    if (config.block_size != 4096) {
        throw std::invalid_argument(
            "simulator input requires --logical-block-size-bytes 4096");
    }
    if (!config.gc_exposure_out.empty()) {
        if (!event_mode || !config.checkpoint_in.empty()) {
            throw std::invalid_argument("GC exposure diagnostics require an empty-start event replay");
        }
        if (config.placement != PlacementKind::ROUND_ROBIN &&
            config.placement != PlacementKind::SEPGC &&
            config.placement != PlacementKind::SEPBIT) {
            throw std::invalid_argument("GC exposure diagnostics require round_robin, SepGC, or SepBIT");
        }
    }
    if (!config.ru_clock_file.empty() ||
        !config.ru_samples_file.empty() ||
        !config.ru_diagnostics_prefix.empty()) {
        if (config.ru_clock_file.empty() ||
            config.ru_samples_file.empty() ||
            config.ru_diagnostics_prefix.empty() ||
            !event_mode ||
            config.prefill_event_files.empty() ||
            !config.checkpoint_in.empty() ||
            (config.placement!=PlacementKind::SEPBIT && config.placement!=PlacementKind::SEPGC)) throw std::invalid_argument("RU lifecycle diagnostics require all three paths and an empty-start prefilled SepBIT/SepGC event replay");
    }
    return config;
}

}  // namespace wasp

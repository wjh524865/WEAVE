#include "Simulator.hpp"
#include "AdaptiveMechanismDiagnostics.hpp"
#include "AdaptivePolicyInput.hpp"
#include "GCMechanismDiagnostics.hpp"
#include "GCExposureDiagnostics.hpp"
#include "RULifecycleDiagnostics.hpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace wasp {

namespace {

uint64_t elapsed_nanoseconds(
    const std::chrono::steady_clock::time_point& started) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count());
}

}  // namespace

SimulatorTiming::SimulatorTiming()
    : prefill_validation_ns(0),
      prefill_apply_ns(0),
      phase_transition_ns(0),
      measurement_validation_ns(0),
      measurement_apply_ns(0),
      gc_batch_ns(0),
      gc_batch_calls(0),
      gc_victim_selection_inclusive_ns(0),
      gc_victim_selection_calls(0),
      gc_candidate_scans(0),
      gc_perform_ns(0),
      gc_migration_ns(0),
      gc_release_ns(0),
      gc_invariant_ns(0),
      gc_victims_reclaimed(0) {}

Simulator::Simulator(const Config& config)
    : config_(config),
      segment_count_(0),
      open_stream_count_(0),
      group_manager_(),
      minos_policy_(),
      minos_source_sha256_(),
      rr_cursor_(0),
      logical_timestamp_(0),
      user_writes_(0),
      migration_writes_(0),
      gc_writes_(0),
      invalidated_pages_(0),
      gc_count_(0),
      prefill_writes_(0),
      trigger_checks_(0),
      percent_trigger_segments_(0),
      default_trigger_segments_(0),
      policy_gc_target_segments_(0),
      gc_trigger_segments_(0),
      migration_reserve_segments_(0),
      wss_safety_reserve_segments_(0),
      max_admissible_wss_blocks_(0),
      minimum_free_segments_(std::numeric_limits<uint64_t>::max()),
      gc_threshold_unmet_count_(0),
      in_gc_(false),
      gc_deferred_(false),
      pending_rewrite_vba_(INVALID_VBA),
      deferred_gc_checks_(0),
      prefill_protocol_seen_(false),
      measurement_phase_started_(false),
      expected_prefill_wss_(0),
      sepgc_host_stream_appends_(0),
      sepgc_gc_stream_appends_(0),
      sepbit_first_write_class2_count_(0),
      avg_segment_lifespan_(std::numeric_limits<double>::infinity()),
      peak_metadata_bytes_(0),
      last_metadata_capacity_(0),
      timing_(),
      gc_mechanism_diagnostics_(),
      gc_exposure_diagnostics_(),
      adaptive_mechanism_diagnostics_() {
    validate_config_and_initialize();
}

Simulator::~Simulator() {}

const SimulatorTiming& Simulator::timing() const {
    return timing_;
}

SimulatorCounters Simulator::counters() const {
    SimulatorCounters result;
    result.host_writes = user_writes_;
    result.migration_writes = migration_writes_;
    result.gc_writes = gc_writes_;
    result.invalidated_pages = invalidated_pages_;
    result.live_pages = static_cast<uint64_t>(active_metadata_size());
    return result;
}

uint64_t Simulator::validate_batch_and_first_vba(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) const {
    if (disk_num > MAX_DISK_NUM) {
        throw std::runtime_error(
            "disk_num exceeds the safe 24-bit range reserved by the hash-table sentinel");
    }
    if (length == 0) {
        throw std::runtime_error("length_4k must be positive");
    }
    if (lba >= LBA_LIMIT || length > LBA_LIMIT - lba) {
        throw std::runtime_error(
            "lba_4k + length_4k exceeds the 40-bit (4 PiB) LBA range");
    }
    return (disk_num << LBA_BITS) | lba;
}

void Simulator::process_prefill_batch(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) {
    if (measurement_phase_started_) {
        throw std::runtime_error("P prefill records are not allowed after M");
    }
    prefill_protocol_seen_ = true;
    const std::chrono::steady_clock::time_point validation_started =
        std::chrono::steady_clock::now();
    const uint64_t first_vba =
        validate_batch_and_first_vba(disk_num, lba, length);
    timing_.prefill_validation_ns += elapsed_nanoseconds(validation_started);
    const std::chrono::steady_clock::time_point apply_started =
        std::chrono::steady_clock::now();
    for (uint64_t offset = 0; offset < length; ++offset) {
        process_prefill_write(first_vba + offset);
    }
    timing_.prefill_apply_ns += elapsed_nanoseconds(apply_started);
}

uint64_t Simulator::process_prefill_union_batch(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) {
    if (measurement_phase_started_) {
        throw std::runtime_error("Prefill union records are not allowed after M");
    }
    prefill_protocol_seen_ = true;
    const std::chrono::steady_clock::time_point validation_started =
        std::chrono::steady_clock::now();
    const uint64_t first_vba =
        validate_batch_and_first_vba(disk_num, lba, length);
    timing_.prefill_validation_ns += elapsed_nanoseconds(validation_started);
    const std::chrono::steady_clock::time_point apply_started =
        std::chrono::steady_clock::now();
    uint64_t inserted = 0;
    for (uint64_t offset = 0; offset < length; ++offset) {
        const uint64_t vba = first_vba + offset;
        if (metadata_contains(vba)) {
            continue;
        }
        process_prefill_write(vba);
        ++inserted;
    }
    timing_.prefill_apply_ns += elapsed_nanoseconds(apply_started);
    return inserted;
}

void Simulator::begin_gc_exposure_measurement() {
    if (ru_diagnostics_) ru_diagnostics_->begin_measurement();
    if (gc_exposure_diagnostics_) gc_exposure_diagnostics_->begin_measurement();
    if (gc_mechanism_diagnostics_) gc_mechanism_diagnostics_->begin_measurement();
    if (adaptive_mechanism_diagnostics_) {
        adaptive_mechanism_diagnostics_->begin_measurement();
    }
}

void Simulator::record_ru_event(unsigned kind, uint64_t volume, uint64_t lba, uint64_t length) {
    if (ru_diagnostics_) ru_diagnostics_->event(kind, volume, lba, length);
}

void Simulator::begin_measurement(uint64_t expected_prefill_wss) {
    const std::chrono::steady_clock::time_point transition_started =
        std::chrono::steady_clock::now();
    if (measurement_phase_started_) {
        throw std::runtime_error("The M phase marker may appear only once");
    }
    prefill_protocol_seen_ = true;
    if (prefill_writes_ != expected_prefill_wss || active_metadata_size() != expected_prefill_wss) {
        throw std::runtime_error(
            "M expected_U differs from the actual prefill: expected=" +
            std::to_string(expected_prefill_wss) +
            ", prefill_writes=" + std::to_string(prefill_writes_) +
            ", metadata_entries=" +
            std::to_string(active_metadata_size()));
    }
    if (!dirty_segment_ids_.empty()) {
        throw std::logic_error(
            "Dirty segments remain after unique-page prefill");
    }
    if (gc_count_ != 0 || gc_writes_ != 0 || in_gc_) {
        throw std::logic_error("The prefill phase must not trigger or count GC");
    }

    if (adaptive_policy() && expected_prefill_wss != 0) {
        adaptive_policy()->begin_measurement(expected_prefill_wss);
    }
    if (free_segment_ids_.size() < gc_trigger_segments_) {
        throw std::runtime_error(
            "Free segments after prefill are below the GC threshold: free=" +
            std::to_string(free_segment_ids_.size()) +
            ", threshold=" + std::to_string(gc_trigger_segments_));
    }
    expected_prefill_wss_ = expected_prefill_wss;
    check_invariants(config_.check_invariants);
    measurement_phase_started_ = true;
    timing_.phase_transition_ns += elapsed_nanoseconds(transition_started);
}

void Simulator::process_measurement_batch(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) {
    if (!measurement_phase_started_) {
        throw std::runtime_error("W measurement records must follow the M marker");
    }
    const std::chrono::steady_clock::time_point validation_started =
        std::chrono::steady_clock::now();
    const uint64_t first_vba =
        validate_batch_and_first_vba(disk_num, lba, length);
    timing_.measurement_validation_ns += elapsed_nanoseconds(
        validation_started);
    const std::chrono::steady_clock::time_point apply_started =
        std::chrono::steady_clock::now();
    for (uint64_t offset = 0; offset < length; ++offset) {
        process_user_write(first_vba + offset);
    }
    timing_.measurement_apply_ns += elapsed_nanoseconds(apply_started);
}

void Simulator::process_online_host_batch(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) {
    if (!measurement_phase_started_) {
        throw std::runtime_error("online host write requires measurement phase");
    }
    const uint64_t first_vba =
        validate_batch_and_first_vba(disk_num, lba, length);
    for (uint64_t offset = 0; offset < length; ++offset) {
        process_online_write(first_vba + offset, false);
    }
}

void Simulator::process_migration_batch(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) {
    if (!measurement_phase_started_) {
        throw std::runtime_error("migration write requires measurement phase");
    }
    const uint64_t first_vba =
        validate_batch_and_first_vba(disk_num, lba, length);
    for (uint64_t offset = 0; offset < length; ++offset) {
        process_online_write(first_vba + offset, true);
    }
}

void Simulator::invalidate_batch(
    uint64_t disk_num,
    uint64_t lba,
    uint64_t length) {
    if (!measurement_phase_started_) {
        throw std::runtime_error("external invalidation requires measurement phase");
    }
    const uint64_t first_vba =
        validate_batch_and_first_vba(disk_num, lba, length);
    for (uint64_t offset = 0; offset < length; ++offset) {
        invalidate_external(first_vba + offset);
    }

}

void Simulator::finish_external_invalidation_batch() {
    if (gc_deferred_ && !dirty_segment_ids_.empty()) {
        run_gc_batch(0);
    }
}

void Simulator::finish_and_print() {
    if (prefill_protocol_seen_ && !measurement_phase_started_) {
        throw std::runtime_error(
            "The prefill phase is missing an M expected_U marker");
    }
    check_invariants(config_.check_invariants);
    if (ru_diagnostics_) {
        for (uint32_t id=0; id<segments_.size(); ++id) {
            const SegmentMeta& s=segments_[id];
            if (s.used_blocks && s.state!=SegmentState::FREE) ru_diagnostics_->snapshot(s.state==SegmentState::SEALED?"end_sealed":"end_open",
                    id,s.class_id,s.used_blocks,s.valid_blocks,logical_timestamp_,user_writes_,avg_segment_lifespan_);
        }
        ru_diagnostics_->finish(user_writes_,gc_writes_,gc_count_,logical_timestamp_);
    }
    if (gc_mechanism_diagnostics_) {
        gc_mechanism_diagnostics_->write_result(gc_writes_);
    }
    if (adaptive_mechanism_diagnostics_) {
        const std::vector<uint32_t>& sealed = group_manager_.sealed_counts();
        std::vector<uint64_t> sealed_units(sealed.begin(), sealed.end());
        std::vector<uint64_t> designated;

        adaptive_mechanism_diagnostics_->record_final_occupancy(sealed_units, designated);
        adaptive_mechanism_diagnostics_->write_result(
            user_writes_, gc_writes_, adaptive_policy()->state_summary());
    }
    if (gc_exposure_diagnostics_) {
        gc_exposure_diagnostics_->write_result(
            user_writes_, gc_writes_, gc_count_, active_metadata_size());
    }

    const double waf =
        user_writes_ == 0
            ? 0.0
            : (static_cast<double>(user_writes_) +
               static_cast<double>(migration_writes_) +
               static_cast<double>(gc_writes_)) /
                  static_cast<double>(user_writes_);
    const uint64_t map_bytes = active_metadata_bytes();
    const size_t map_capacity = active_metadata_capacity();

    std::cout << "\n=== Simulation results ===\n";
    std::cout << "prefill_writes: " << prefill_writes_ << "\n";
    std::cout << "prefill_expected_wss: " << expected_prefill_wss_
              << "\n";
    std::cout << "measurement_phase_started: "
              << (measurement_phase_started_ ? 1 : 0) << "\n";
    if (config_.placement == PlacementKind::SEPGC) {
        std::cout << "sepgc_host_stream_appends: "
                  << sepgc_host_stream_appends_ << "\n";
        std::cout << "sepgc_gc_stream_appends: "
                  << sepgc_gc_stream_appends_ << "\n";
    }

    if (minos_policy_) {
        std::cout << "minos_policy_state: "
                  << minos_policy_->state_summary() << "\n";
        std::cout << "minos_source_sha256: "
                  << minos_source_sha256_ << "\n";
        std::cout << "minos_active_frontiers: "
                  << group_manager_.active_frontiers() << "\n";
    }
    std::cout << "User write blocks: " << user_writes_ << "\n";
    std::cout << "Migration write blocks: " << migration_writes_ << "\n";
    std::cout << "GC write blocks: " << gc_writes_ << "\n";
    std::cout << "Externally invalidated pages: " << invalidated_pages_ << "\n";
    std::cout << "Total physical write blocks: "
              << user_writes_ + migration_writes_ + gc_writes_ << "\n";
    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Write amplification factor: " << waf << "\n";
    std::cout << "GC invocations: " << gc_count_ << "\n";
    std::cout << "trigger_checks: " << trigger_checks_ << "\n";
    std::cout << "deferred_gc_checks: " << deferred_gc_checks_
              << "\n";
    std::cout << "gc_threshold_unmet_count: "
              << gc_threshold_unmet_count_ << "\n";

    std::cout << "free_segments_at_finish: "
              << free_segment_ids_.size() << "\n";
    std::cout << "minimum_free_segments: " << minimum_free_segments_
              << "\n";
    std::cout << "metadata_entries: " << active_metadata_size() << "\n";
    std::cout << "metadata_map_capacity_slots: " << map_capacity << "\n";
    std::cout << "metadata_map_capacity_bytes: " << map_bytes << "\n";
    std::cout << "basic_metadata_bytes_at_capacity: "
              << static_cast<uint64_t>(map_capacity) *
                     (sizeof(uint64_t) + sizeof(BasicBlockInfo))
              << "\n";
    std::cout << "sepbit_metadata_bytes_at_capacity: "
              << static_cast<uint64_t>(map_capacity) *
                     (sizeof(uint64_t) + sizeof(SepBITBlockInfo))
              << "\n";
    std::cout << "minos_metadata_bytes_at_capacity: "
              << static_cast<uint64_t>(map_capacity) *
                     (sizeof(uint64_t) + sizeof(AdaptiveBlockInfo))
              << "\n";
    std::cout << "physical_slot_bytes: "
              << static_cast<uint64_t>(physical_slots_.capacity()) *
                     sizeof(uint64_t)
              << "\n";
    std::cout << "peak_metadata_estimate_bytes: " << peak_metadata_bytes_
              << "\n";
    std::cout << "max_admissible_wss_blocks: "
              << max_admissible_wss_blocks_ << "\n";
    std::cout << "wss_safety_reserve_segments: "
              << wss_safety_reserve_segments_ << "\n";
    std::cout << "gc_percent_trigger_free_segments: "
              << percent_trigger_segments_ << "\n";
    std::cout << "gc_default_trigger_free_segments: "
              << default_trigger_segments_ << "\n";
    std::cout << "gc_configured_trigger_free_segments: "
              << config_.gc_trigger_segments << "\n";
    std::cout << "gc_effective_trigger_free_segments: "
              << gc_trigger_segments_ << "\n";
    std::cout << "gc_policy_target_free_segments: "
              << policy_gc_target_segments_ << "\n";
    std::cout << "gc_trigger_watermark_blocks: "
              << gc_trigger_segments_ *
                     static_cast<uint64_t>(config_.segment_size)
              << "\n";
    std::cout << "gc_migration_safety_floor_free_segments: "
              << migration_reserve_segments_ + 1ULL
              << "\n";
    std::cout << "gc_host_seal_floor_free_segments: "
              << migration_reserve_segments_
              << "\n";
    std::cout << "sepbit_first_write_class2_count: "
              << sepbit_first_write_class2_count_
              << "\n";
}

void Simulator::validate_config_and_initialize() {
    if (config_.block_size != 4096) {
        throw std::invalid_argument(
            "The address unit is fixed at 4 KiB; "
            "--logical-block-size-bytes must be 4096");
    }
    if (config_.segment_size == 0 || config_.ssd_capacity == 0) {
        throw std::invalid_argument("Segment size and SSD capacity must be positive");
    }
    if (config_.ssd_capacity % config_.segment_size != 0) {
        throw std::invalid_argument(
            "--physical-capacity-blocks must be "
            "an integer multiple of --segment-size-blocks");
    }
    if (config_.ssd_capacity >
        static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::invalid_argument(
            "--physical-capacity-blocks exceeds the local size_t range");
    }
    const uint64_t segment_count =
        config_.ssd_capacity / config_.segment_size;
    if (segment_count == 0 || segment_count >= std::numeric_limits<uint32_t>::max()) {
        throw std::invalid_argument("Segment count exceeds the uint32 range");
    }
    segment_count_ = static_cast<uint32_t>(segment_count);

    const bool adaptive = config_.placement == PlacementKind::MINOS;
    open_stream_count_ = adaptive
        ? config_.max_open_segments
        : config_.open_segments;
    std::vector<uint8_t> frontier_classes(open_stream_count_, 0);
    if (adaptive) {
        // Active frontiers are configured from the policy's own bootstrap
        // group count once it exists; see below.
    } else {
        const wasp_ssd_placement placement =
            static_cast<wasp_ssd_placement>(config_.placement);
        if (!wasp_ssd_placement_policy_valid(
                placement, open_stream_count_)) {
            throw std::invalid_argument(
                "internal placement does not support configured open streams");
        }
        for (uint32_t slot = 0; slot < open_stream_count_; ++slot) {
            const uint8_t class_id = wasp_ssd_placement_stream_class(
                placement, open_stream_count_, slot);
            if (class_id == UINT8_MAX) {
                throw std::logic_error(
                    "internal placement returned invalid stream class");
            }
            frontier_classes[slot] = class_id;
        }
        group_manager_.configure(frontier_classes);
    }
    if (open_stream_count_ == 0 || open_stream_count_ >= segment_count_) {
        throw std::invalid_argument("Open-segment count must be smaller than the total segment count");
    }
    migration_reserve_segments_ =
        std::min<uint64_t>(
            open_stream_count_,
            static_cast<uint64_t>(config_.segment_size));
    percent_trigger_segments_ =
        (static_cast<uint64_t>(segment_count_) + 999ULL) / 1000ULL;
    const uint64_t migration_safety_floor =
        migration_reserve_segments_ + 1ULL;
    const uint64_t hard_trigger_floor =
        std::max<uint64_t>(
            open_stream_count_,
            migration_safety_floor);
    default_trigger_segments_ =
        std::max(percent_trigger_segments_, hard_trigger_floor);
    if (config_.gc_trigger_segments != 0 && config_.gc_trigger_segments < hard_trigger_floor) {
        throw std::invalid_argument(
            "--gc-trigger-free-segments must be at least "
            "max(open_streams, min(open_streams, segment_size) + 1)；"
            "to satisfy both open-stream and victim-copy space requirements");
    }
    gc_trigger_segments_ =
        config_.gc_trigger_segments == 0
            ? default_trigger_segments_
            : config_.gc_trigger_segments;
    policy_gc_target_segments_ = gc_trigger_segments_;

    const uint64_t segments_after_open =
        static_cast<uint64_t>(segment_count_) - open_stream_count_;
    if (gc_trigger_segments_ >= segments_after_open) {
        throw std::invalid_argument(
            "Insufficient segments: requires total_segments >= "
            "open_streams + gc_trigger_free_segments + 1");
    }
    wss_safety_reserve_segments_ =
        static_cast<uint64_t>(open_stream_count_) +
        gc_trigger_segments_;
    max_admissible_wss_blocks_ =
        (static_cast<uint64_t>(segment_count_) -
         wss_safety_reserve_segments_) *
        static_cast<uint64_t>(config_.segment_size);

    if (config_.placement == PlacementKind::MINOS) {
        const MinosPolicyInput input =
            read_minos_policy_input(config_.policy_config);
        ssd_policy::minos::PolicyConfig policy_config = input.policy;
        policy_config.pages_per_segment = config_.segment_size;
        policy_config.total_segments = segment_count_;
        minos_policy_.reset(new ssd_policy::minos::Policy(policy_config));
        minos_source_sha256_ = input.source_sha256;
    }
    if (adaptive) {
        // paper's four-stream low-accuracy fallback and may later expand to
        // HOT + up to ten intermediate groups + Frozen.
        const uint32_t initial_groups = ssd_policy::minos::MINOS_PHYSICAL_STREAMS;
        if (initial_groups == 0 || initial_groups > open_stream_count_) {
            throw std::invalid_argument(
                "adaptive policy bootstrap groups exceed --max-open-segments");
        }
        group_manager_.configure_dynamic(open_stream_count_, initial_groups);
    }

    // A checkpoint restore reconstructs every state container below.  Avoid
    // first touching an empty physical-slot array of SSD-capacity size only
    // to overwrite it immediately in load_checkpoint().  Geometry and safety
    // limits are still fully validated before the checkpoint header is read.
    const bool restore_from_checkpoint =
        !config_.checkpoint_in.empty() ||
        !config_.checkpoint_inspect.empty();
    if (restore_from_checkpoint) {
        return;
    }

    segments_.resize(segment_count_);
    if (adaptive_policy()) {
        adaptive_unit_stamp_.assign(
            segment_count_, std::numeric_limits<uint64_t>::max());
    }
    physical_slots_.assign(
        static_cast<size_t>(config_.ssd_capacity), INVALID_VBA);
    free_segment_ids_.reserve(segment_count_);
    sealed_segment_ids_.reserve(segment_count_);
    dirty_segment_ids_.reserve(segment_count_);
    open_segment_ids_.assign(open_stream_count_, INVALID_SEGMENT);

    // Stack pop_back() still allocates segment IDs in ascending order.
    for (uint64_t id = segment_count_; id > 0; --id) {
        free_segment_ids_.push_back(static_cast<uint32_t>(id - 1));
    }
    for (uint32_t slot = 0; slot < open_stream_count_; ++slot) {
        if (group_manager_.frontier_active(slot)) {
            open_new_segment(slot);
        }
    }

    const size_t metadata_reserve = metadata_reserve_entries();
    if (config_.placement == PlacementKind::SEPBIT) {
        sepbit_metadata_.reserve(metadata_reserve);
    } else if (adaptive) {
        adaptive_metadata_.reserve(metadata_reserve);
    } else {
        basic_metadata_.reserve(metadata_reserve);
    }
    update_peak_metadata_estimate();
    if (!config_.gc_mechanism_labels.empty()) {
        gc_mechanism_diagnostics_.reset(new GCMechanismDiagnostics(
            config_.gc_mechanism_labels,
            config_.gc_mechanism_out,
            segment_count_,
            config_.segment_size));
    }
    if (!config_.gc_exposure_out.empty()) {
        gc_exposure_diagnostics_.reset(new GCExposureDiagnostics(
            config_.gc_exposure_out, segment_count_));
    }
    if (!config_.ru_diagnostics_prefix.empty()) {
        ru_diagnostics_.reset(new RULifecycleDiagnostics(config_.ru_clock_file,
            config_.ru_samples_file,config_.ru_diagnostics_prefix,segment_count_));
    }
    if (!config_.adaptive_mechanism_out.empty()) {
        if (adaptive_policy() == NULL) {
            throw std::logic_error(
                "adaptive mechanism diagnostics requested without an adaptive policy");
        }
        adaptive_mechanism_diagnostics_.reset(new AdaptiveMechanismDiagnostics(
            config_.adaptive_mechanism_out,
            adaptive_policy()->name(),
            open_stream_count_));
    }
}

uint64_t Simulator::segment_base(uint32_t segment_id) const {
    return static_cast<uint64_t>(segment_id) *
           static_cast<uint64_t>(config_.segment_size);
}

void Simulator::open_new_segment(uint32_t open_slot) {
    if (open_slot >= open_segment_ids_.size()) {
        throw std::logic_error("Open slot is out of range");
    }
    if (open_segment_ids_[open_slot] != INVALID_SEGMENT) {
        throw std::logic_error("Attempted to overwrite an occupied open slot");
    }
    if (!group_manager_.frontier_active(open_slot)) {
        throw std::logic_error("cannot open an inactive group frontier");
    }
    if (free_segment_ids_.empty()) {

        throw std::runtime_error(
            "No free segment can restore the open stream; GC headroom or capacity is insufficient");
    }
    const uint32_t segment_id = free_segment_ids_.back();
    free_segment_ids_.pop_back();
    minimum_free_segments_ = std::min<uint64_t>(
        minimum_free_segments_, free_segment_ids_.size());
    SegmentMeta& segment = segments_[segment_id];
    if (segment.state != SegmentState::FREE ||
        segment.used_blocks != 0 ||
        segment.valid_blocks != 0 ||
        segment.invalid_blocks != 0) {
        throw std::logic_error("Free-segment metadata is not empty");
    }
    segment.state = SegmentState::OPEN;
    segment.open_slot = open_slot;
    segment.class_id = group_manager_.class_for_frontier(open_slot);
    segment.seal_timestamp = std::numeric_limits<uint64_t>::max();
    if (adaptive_policy()) {
        adaptive_unit_stamp_[segment_id] =
            adaptive_policy()->stamps_units_at_open()
                ? (minos_policy_
                       ? user_writes_
                       : adaptive_policy()->ingress_clock())
                : std::numeric_limits<uint64_t>::max();
    }
    segment.creation_timestamp =
        config_.placement == PlacementKind::SEPBIT &&
                segment.class_id == 1
            ? logical_timestamp_
            : std::numeric_limits<uint64_t>::max();
    open_segment_ids_[open_slot] = segment_id;
}

void Simulator::seal_open_segment(
    uint32_t open_slot,
    bool schedule_gc) {
    if (open_slot >= open_segment_ids_.size()) {
        throw std::logic_error("Open slot to seal is out of range");
    }
    const uint32_t segment_id = open_segment_ids_[open_slot];
    if (segment_id == INVALID_SEGMENT) {
        throw std::logic_error("Open slot is empty when sealing");
    }
    SegmentMeta& segment = segments_[segment_id];
    if (segment.state != SegmentState::OPEN || segment.used_blocks != config_.segment_size) {
        throw std::logic_error("Only full open segments may be sealed");
    }
    segment.state = SegmentState::SEALED;
    segment.open_slot = INVALID_SLOT;
    segment.seal_timestamp = logical_timestamp_;
    if (ru_diagnostics_) ru_diagnostics_->seal(segment_id,segment.class_id,
        segment.used_blocks,segment.valid_blocks,logical_timestamp_,user_writes_,avg_segment_lifespan_);
    if (adaptive_policy() && !adaptive_policy()->stamps_units_at_open()) {
        adaptive_unit_stamp_[segment_id] =
            minos_policy_ ? user_writes_ : adaptive_policy()->ingress_clock();
    }
    segment.sealed_position =
        static_cast<uint32_t>(sealed_segment_ids_.size());
    sealed_segment_ids_.push_back(segment_id);
    group_manager_.on_seal(segment.class_id);

    open_segment_ids_[open_slot] = INVALID_SEGMENT;
    if (segment.invalid_blocks > 0) {
        mark_segment_dirty(segment_id);
    }

    open_new_segment(open_slot);

    if (schedule_gc) {
        ++trigger_checks_;
        if (gc_required()) {
            run_gc_batch(0);
        }
    }
}

uint64_t Simulator::append_to_open(
    uint32_t open_slot,
    uint64_t vba,
    bool schedule_gc_after_seal) {
    if (open_slot >= open_segment_ids_.size()) {
        throw std::logic_error("Placement returned an invalid open slot");
    }
    const uint32_t segment_id = open_segment_ids_[open_slot];
    if (segment_id == INVALID_SEGMENT) {
        throw std::runtime_error("Target class or stream has no open segment");
    }
    SegmentMeta& segment = segments_[segment_id];
    if (segment.state != SegmentState::OPEN || segment.used_blocks >= config_.segment_size) {
        throw std::logic_error("Target segment is not writable");
    }
    const uint32_t offset = segment.used_blocks;
    const uint64_t pba = segment_base(segment_id) + offset;
    physical_slots_[static_cast<size_t>(pba)] = vba;
    if (ru_diagnostics_) ru_diagnostics_->append(segment_id,segment.class_id,vba,
        !measurement_phase_started_,schedule_gc_after_seal,logical_timestamp_,user_writes_);
    if (gc_exposure_diagnostics_) {
        gc_exposure_diagnostics_->record_append(segment_id, logical_timestamp_);
    }
    if (gc_mechanism_diagnostics_) {
        gc_mechanism_diagnostics_->record_append(segment_id, vba);
    }
    ++segment.used_blocks;
    ++segment.valid_blocks;
    if (config_.placement == PlacementKind::SEPGC) {
        if (open_slot == 0) {
            ++sepgc_host_stream_appends_;
        } else if (open_slot == 1) {
            ++sepgc_gc_stream_appends_;
        } else {
            throw std::logic_error("SepGC placement returned an invalid stream");
        }
    }

    // Caller updates VBA->PBA before scheduling GC, because the newly
    // written full segment is immediately eligible as a victim.
    (void)schedule_gc_after_seal;
    return pba;
}

void Simulator::maybe_seal_after_metadata_update(
    uint32_t open_slot,
    bool schedule_gc) {
    const uint32_t segment_id = open_segment_ids_[open_slot];
    if (segment_id != INVALID_SEGMENT && segments_[segment_id].used_blocks == config_.segment_size) {
        seal_open_segment(open_slot, schedule_gc);
    }
}

bool Simulator::invalidate_old_location(
    uint64_t vba,
    uint64_t old_pba) {
    if (old_pba == INVALID_PBA) {
        return false;
    }
    if (old_pba >= physical_slots_.size() || physical_slots_[static_cast<size_t>(old_pba)] != vba) {
        throw std::logic_error("VBA-to-PBA mapping differs from the physical-slot reverse mapping");
    }
    const uint32_t segment_id =
        static_cast<uint32_t>(old_pba / config_.segment_size);
    SegmentMeta& segment = segments_[segment_id];
    if (segment.state == SegmentState::FREE || segment.valid_blocks == 0) {
        throw std::logic_error("Attempted to invalidate a free segment or a segment with no valid blocks");
    }
    physical_slots_[static_cast<size_t>(old_pba)] = INVALID_VBA;
    --segment.valid_blocks;
    ++segment.invalid_blocks;

    if (segment.state == SegmentState::SEALED && segment.invalid_blocks == 1) {
        mark_segment_dirty(segment_id);
    }
    return segment.state == SegmentState::SEALED;
}

uint32_t Simulator::select_basic_user_open_slot(uint64_t vba) {
    uint64_t cursor = rr_cursor_;
    const uint32_t slot = wasp_ssd_placement_choose_stream(
        static_cast<wasp_ssd_placement>(config_.placement), open_stream_count_,
        vba, &cursor, logical_timestamp_, UINT64_MAX, 0, 0,
        avg_segment_lifespan_);
    if (slot == UINT32_MAX) {
        throw std::logic_error("invalid basic host policy state");
    }
    rr_cursor_ = static_cast<size_t>(cursor);
    return slot;
}

uint32_t Simulator::select_basic_gc_open_slot(uint64_t vba) {
    uint64_t cursor = rr_cursor_;
    const uint32_t slot = wasp_ssd_placement_choose_stream(
        static_cast<wasp_ssd_placement>(config_.placement), open_stream_count_,
        vba, &cursor, logical_timestamp_, UINT64_MAX, 0, 1,
        avg_segment_lifespan_);
    if (slot == UINT32_MAX) {
        throw std::logic_error("invalid basic GC policy state");
    }
    rr_cursor_ = static_cast<size_t>(cursor);
    return slot;
}

uint32_t Simulator::select_sepbit_user_slot(
    const SepBITBlockInfo& info) const {
    const uint32_t slot = wasp_ssd_placement_choose_stream(
        WASP_SSD_SEPBIT, open_stream_count_, 0, NULL, logical_timestamp_,
        info.last_user_write_timestamp, 0, 0, avg_segment_lifespan_);
    if (slot == UINT32_MAX) {
        throw std::logic_error("invalid SepBIT host policy state");
    }
    return slot;
}

uint32_t Simulator::select_sepbit_gc_slot(
    uint64_t vba,
    const SepBITBlockInfo& info) const {
    if (info.pba == INVALID_PBA || info.pba >= physical_slots_.size()) {
        throw std::logic_error("SepBIT GC is missing a valid previous PBA");
    }
    const uint32_t origin_segment =
        static_cast<uint32_t>(info.pba / config_.segment_size);
    const uint8_t origin_class = segments_[origin_segment].class_id;
    const uint32_t slot = wasp_ssd_placement_choose_stream(
        WASP_SSD_SEPBIT, open_stream_count_, vba, NULL, logical_timestamp_,
        info.last_user_write_timestamp, origin_class, 1, avg_segment_lifespan_);
    if (slot == UINT32_MAX) {
        throw std::logic_error("invalid SepBIT GC policy state");
    }
    return slot;
}

bool Simulator::metadata_contains(uint64_t vba) const {
    if (config_.placement == PlacementKind::SEPBIT) {
        return sepbit_metadata_.find(vba) != nullptr;
    }

    if (config_.placement == PlacementKind::MINOS) {
        return adaptive_metadata_.find(vba) != nullptr;
    }
    return basic_metadata_.find(vba) != nullptr;
}

void Simulator::enforce_wss_admission(uint64_t vba) const {
    if (active_metadata_size() >= max_admissible_wss_blocks_ && !metadata_contains(vba)) {
        throw std::runtime_error(
            "Exact WSS exceeds safe logical capacity: current unique VBA=" +
            std::to_string(active_metadata_size()) +
            "; inserting another page would exceed max_admissible_wss_blocks=" +
            std::to_string(max_admissible_wss_blocks_) +
            "; the simulator requires WSS + (open_streams + "
            "gc_trigger_free_segments) * segment_size "
            "<= ssd_capacity");
    }
}

void Simulator::enforce_deferred_host_seal_safety(
    uint32_t open_slot) {
    if (!gc_deferred_) {
        return;
    }
    if (open_slot >= open_segment_ids_.size()) {
        throw std::logic_error("Deferred GC found an out-of-range open slot");
    }
    const uint32_t segment_id = open_segment_ids_[open_slot];
    if (segment_id == INVALID_SEGMENT) {
        throw std::logic_error("Deferred GC found a missing open segment");
    }
    const SegmentMeta& segment = segments_[segment_id];
    const bool next_write_seals =
        segment.used_blocks + 1U == config_.segment_size;
    // An unresolved GC cycle must retain space for its next relocation.
    const uint64_t deferred_seal_floor = migration_reserve_segments_;

    if (next_write_seals && free_segment_ids_.size() <= deferred_seal_floor) {
        std::string detail =
            "The GC threshold has not been restored and the current write would seal an open segment; "
            "refusing to reduce free segments below the safe sealing threshold: free=" +
            std::to_string(free_segment_ids_.size()) +
            ", seal_floor=" +
            std::to_string(deferred_seal_floor);

        throw std::runtime_error(detail);
    }
}

void Simulator::process_prefill_write(uint64_t vba) {
    enforce_wss_admission(vba);
    if (gc_exposure_diagnostics_) {
        gc_exposure_diagnostics_->record_prefill(vba, logical_timestamp_);
    }
    uint32_t open_slot = 0;
    uint64_t new_pba = INVALID_PBA;

    if (config_.placement == PlacementKind::SEPBIT) {
        SepBITBlockInfo& info = sepbit_metadata_[vba];
        note_metadata_capacity_change();
        open_slot = select_sepbit_user_slot(info);
        if (open_slot != 1 || info.pba != INVALID_PBA) {
            throw std::logic_error(
                "SepBIT prefill first writes must enter class 2");
        }
        ++sepbit_first_write_class2_count_;
        new_pba = append_to_open(open_slot, vba, false);
        info.pba = new_pba;
        info.last_user_write_timestamp = logical_timestamp_;
    } else if (config_.placement == PlacementKind::MINOS) {
        AdaptiveBlockInfo& info = adaptive_metadata_[vba];
        note_metadata_capacity_change();
        if (info.pba != INVALID_PBA) {
            throw std::logic_error("adaptive prefill contains duplicate VBA");
        }
        const ssd_policy::AdaptivePlacement placement =
            place_adaptive_prefill(vba);
        open_slot = placement.group;
        new_pba = append_to_open(open_slot, vba, false);
        info.pba = new_pba;
        info.policy_state = placement.page_state;
    } else {
        BasicBlockInfo& info = basic_metadata_[vba];
        note_metadata_capacity_change();
        if (info.pba != INVALID_PBA) {
            throw std::logic_error("A prefill first write unexpectedly holds a previous PBA");
        }
        open_slot = select_basic_user_open_slot(vba);
        new_pba = append_to_open(open_slot, vba, false);
        info.pba = new_pba;
    }

    (void)new_pba;
    ++prefill_writes_;
    ++logical_timestamp_;
    maybe_seal_after_metadata_update(open_slot, false);
}

void Simulator::process_user_write(uint64_t vba) {
    if (!metadata_contains(vba)) {
        throw std::runtime_error(
            "W measurement accessed an unfilled VBA=" +
            std::to_string(vba));
    }
    process_online_write(vba, false);
}

void Simulator::process_online_write(uint64_t vba, bool migration) {
    if (gc_exposure_diagnostics_ && migration) {
        throw std::runtime_error("GC exposure diagnostics do not support migration writes");
    }
    enforce_wss_admission(vba);
    if (gc_exposure_diagnostics_) {
        gc_exposure_diagnostics_->record_host_write(vba, logical_timestamp_);
    }

    uint32_t open_slot = 0;
    uint64_t new_pba = INVALID_PBA;

    if (config_.placement == PlacementKind::SEPBIT) {
        SepBITBlockInfo* info = sepbit_metadata_.find(vba);
        if (info == NULL) {
            info = &sepbit_metadata_[vba];
            note_metadata_capacity_change();
        }
        open_slot = select_sepbit_user_slot(*info);
        const bool created_sealed_garbage =
            invalidate_old_location(vba, info->pba);
        if (created_sealed_garbage && gc_deferred_) {
            info->pba = INVALID_PBA;
            pending_rewrite_vba_ = vba;
            ++deferred_gc_checks_;
            run_gc_batch(1);
            pending_rewrite_vba_ = INVALID_VBA;
        }
        enforce_deferred_host_seal_safety(open_slot);
        new_pba = append_to_open(open_slot, vba, true);
        info->pba = new_pba;
        info->last_user_write_timestamp = logical_timestamp_;
    } else if (config_.placement == PlacementKind::MINOS) {
        AdaptiveBlockInfo* info = adaptive_metadata_.find(vba);
        if (info == NULL) {
            info = &adaptive_metadata_[vba];
            note_metadata_capacity_change();
        }
        const ssd_policy::AdaptivePlacement placement =
            place_adaptive_ingress(vba, migration, *info);
        open_slot = placement.group;
        const bool created_sealed_garbage =
            invalidate_old_location(vba, info->pba);
        if (created_sealed_garbage && gc_deferred_) {
            info->pba = INVALID_PBA;
            pending_rewrite_vba_ = vba;
            ++deferred_gc_checks_;
            run_gc_batch(
                1);
            pending_rewrite_vba_ = INVALID_VBA;
        }
        enforce_deferred_host_seal_safety(open_slot);
        new_pba = append_to_open(open_slot, vba, true);
        info->pba = new_pba;
        info->policy_state = placement.page_state;
    } else {
        BasicBlockInfo* info = basic_metadata_.find(vba);
        if (info == NULL) {
            info = &basic_metadata_[vba];
            note_metadata_capacity_change();
        }
        open_slot = select_basic_user_open_slot(vba);
        const bool created_sealed_garbage =
            invalidate_old_location(vba, info->pba);
        if (created_sealed_garbage && gc_deferred_) {
            info->pba = INVALID_PBA;
            pending_rewrite_vba_ = vba;
            ++deferred_gc_checks_;
            run_gc_batch(1);
            pending_rewrite_vba_ = INVALID_VBA;
        }
        enforce_deferred_host_seal_safety(open_slot);
        new_pba = append_to_open(open_slot, vba, true);
        info->pba = new_pba;
    }

    (void)new_pba;
    if (migration) {
        ++migration_writes_;
    } else {
        ++user_writes_;
    }
    ++logical_timestamp_;

    maybe_seal_after_metadata_update(open_slot, true);
    finish_adaptive_ingress();

}

void Simulator::invalidate_external(uint64_t vba) {

    uint64_t old_pba = INVALID_PBA;
    if (config_.placement == PlacementKind::SEPBIT) {
        const SepBITBlockInfo* info = sepbit_metadata_.find(vba);
        if (info == NULL) {
            throw std::runtime_error(
                "cannot invalidate non-live VBA=" + std::to_string(vba));
        }
        old_pba = info->pba;
    } else if (config_.placement == PlacementKind::MINOS) {
        const AdaptiveBlockInfo* info = adaptive_metadata_.find(vba);
        if (info == NULL) {
            throw std::runtime_error(
                "cannot invalidate non-live adaptive VBA=" + std::to_string(vba));
        }
        old_pba = info->pba;
    } else {
        const BasicBlockInfo* info = basic_metadata_.find(vba);
        if (info == NULL) {
            throw std::runtime_error(
                "cannot invalidate non-live VBA=" + std::to_string(vba));
        }
        old_pba = info->pba;
    }
    invalidate_old_location(vba, old_pba);
    bool erased = false;
    if (config_.placement == PlacementKind::SEPBIT) {
        erased = sepbit_metadata_.erase(vba);
    } else if (config_.placement == PlacementKind::MINOS) {
        const AdaptiveBlockInfo* info = adaptive_metadata_.find(vba);
        if (info == NULL) {
            throw std::logic_error("adaptive metadata disappeared before forget");
        }
        adaptive_policy()->observe_invalidation(info->policy_state);

        erased = adaptive_metadata_.erase(vba);
        update_peak_metadata_estimate();
    } else {
        erased = basic_metadata_.erase(vba);
    }
    if (!erased) {
        throw std::logic_error("live VBA disappeared during invalidation");
    }
    if (gc_exposure_diagnostics_) gc_exposure_diagnostics_->record_delete(vba);
    ++invalidated_pages_;
}

uint64_t Simulator::metadata_pba(uint64_t vba) const {
    if (config_.placement == PlacementKind::SEPBIT) {
        const SepBITBlockInfo* info = sepbit_metadata_.find(vba);
        return info ? info->pba : INVALID_PBA;
    }

    if (config_.placement == PlacementKind::MINOS) {
        const AdaptiveBlockInfo* info = adaptive_metadata_.find(vba);
        return info ? info->pba : INVALID_PBA;
    }
    const BasicBlockInfo* info = basic_metadata_.find(vba);
    return info ? info->pba : INVALID_PBA;
}

void Simulator::migrate_gc_block(uint64_t vba, uint64_t old_pba) {
    uint32_t open_slot = 0;
    uint64_t new_pba = INVALID_PBA;
    if (config_.placement == PlacementKind::SEPBIT) {
        SepBITBlockInfo* info = sepbit_metadata_.find(vba);
        if (info == NULL) {
            throw std::logic_error("GC VBA is missing from SepBIT metadata");
        }
        if (info->pba != old_pba) {
            throw std::logic_error(
                "GC found a nonempty slot without a SepBIT metadata back-reference");
        }
        open_slot = select_sepbit_gc_slot(vba, *info);
        new_pba = append_to_open(open_slot, vba, false);
        info->pba = new_pba;
    } else if (config_.placement == PlacementKind::MINOS) {
        AdaptiveBlockInfo* info = adaptive_metadata_.find(vba);
        if (info == NULL || info->pba != old_pba) {
            throw std::logic_error(
                "adaptive GC slot is not referenced by exact metadata");
        }
        const ssd_policy::AdaptivePlacement placement =
            relocate_adaptive_page(vba, old_pba, *info);
        open_slot = placement.group;
        new_pba = append_to_open(open_slot, vba, false);
        info->pba = new_pba;
        info->policy_state = placement.page_state;
    } else {
        BasicBlockInfo* info = basic_metadata_.find(vba);
        if (info == NULL) {
            throw std::logic_error("GC VBA is missing from metadata");
        }
        if (info->pba != old_pba) {
            throw std::logic_error(
                "GC found a nonempty slot without a metadata back-reference");
        }
        open_slot = select_basic_gc_open_slot(vba);
        new_pba = append_to_open(open_slot, vba, false);
        info->pba = new_pba;
    }
    physical_slots_[static_cast<size_t>(old_pba)] = INVALID_VBA;
    if (gc_exposure_diagnostics_) {
        gc_exposure_diagnostics_->record_copy(vba, logical_timestamp_);
    }
    ++gc_writes_;
    maybe_seal_after_metadata_update(open_slot, false);
}

}  // namespace wasp

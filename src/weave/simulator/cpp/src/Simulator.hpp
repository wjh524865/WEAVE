#pragma once

#include "foundation/cpp/FlatHashMap.hpp"
#include "GroupManager.hpp"
#include "ssd_policy/minos/Policy.hpp"
#include "ssd_policy/PlacementPolicy.h"
#include "ssd_policy/VictimPolicy.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace wasp {

class GCMechanismDiagnostics;
class GCExposureDiagnostics;
class RULifecycleDiagnostics;
class AdaptiveMechanismDiagnostics;

const uint64_t INVALID_VBA = std::numeric_limits<uint64_t>::max();
const uint64_t INVALID_PBA = std::numeric_limits<uint64_t>::max();
const uint32_t INVALID_SEGMENT = std::numeric_limits<uint32_t>::max();
const uint32_t INVALID_SLOT = std::numeric_limits<uint32_t>::max();
// A 40-bit 4KiB LBA covers 4 PiB per logical disk. The remaining 24 bits
// identify the logical disk while keeping the VBA a single uint64_t.
// MAX_DISK_NUM leaves the all-ones disk prefix unused, so no legal
// disk/LBA pair can alias INVALID_VBA.
const uint64_t LBA_BITS = 40;
const uint64_t LBA_LIMIT = 1ULL << LBA_BITS;
const uint64_t MAX_DISK_NUM = (1ULL << (64 - LBA_BITS)) - 2;

enum class SegmentState : uint8_t {
    FREE = 0,
    OPEN = 1,
    SEALED = 2
};

enum class PlacementKind {
    ROUND_ROBIN = WASP_SSD_ROUND_ROBIN,
    HASH_BASED = WASP_SSD_HASH_BASED,
    SEPGC = WASP_SSD_SEPGC,
    SEPBIT = WASP_SSD_SEPBIT,
    // ssd_policy and its future-label input remains a simulator adapter.
    MINOS = 7
};

enum class GCKind {
    GREEDY = WASP_SSD_GREEDY,
    FIFO = WASP_SSD_FIFO,
    COST_BENEFIT = WASP_SSD_COST_BENEFIT,
    NATIVE = 3
};

struct SegmentMeta {
    uint32_t used_blocks;
    uint32_t valid_blocks;
    uint32_t invalid_blocks;
    uint32_t sealed_position;
    uint32_t dirty_position;
    uint32_t open_slot;
    uint64_t seal_timestamp;
    uint64_t creation_timestamp;
    SegmentState state;
    uint8_t class_id;

    SegmentMeta();
};

struct BasicBlockInfo {
    uint64_t pba;

    BasicBlockInfo();
};

struct SepBITBlockInfo {
    uint64_t pba;
    uint64_t last_user_write_timestamp;

    SepBITBlockInfo();
};

struct AdaptiveBlockInfo {
    uint64_t pba;
    ssd_policy::AdaptivePageState policy_state;

    AdaptiveBlockInfo();
};

struct Config {
    PlacementKind placement;
    GCKind gc;
    uint32_t segment_size;
    uint32_t open_segments;
    uint32_t max_open_segments;
    bool open_segments_set;
    uint64_t ssd_capacity;
    uint32_t block_size;
    uint64_t vba_estimate;
    uint64_t gc_trigger_segments;
    bool debug;
    bool check_invariants;
    std::string replay_manifest;
    std::vector<std::string> event_files;
    std::string checkpoint_in;
    std::string checkpoint_inspect;
    std::string checkpoint_extract;
    std::string live_segment_selection;
    std::string selected_live_pages_out;
    std::string checkpoint_out;
    bool discard_final_state;
    std::string live_pages_out;
    std::string live_counts_layout;
    std::string live_counts_out;
    std::string gc_mechanism_labels;
    std::string gc_mechanism_out;
    std::string gc_exposure_out;
    std::string ru_clock_file, ru_samples_file, ru_diagnostics_prefix;
    std::string adaptive_mechanism_out;
    std::vector<std::string> prefill_event_files;
    bool prefill_online_events;
    uint64_t measurement_start_host_pages;
    bool measurement_start_host_pages_set;
    std::string policy_config;

    Config();
};

// All durations are accumulated in nanoseconds. The simulator emits them
// once after a complete run; hot paths never print per-GC or per-input logs.
struct SimulatorTiming {
    uint64_t prefill_validation_ns;
    uint64_t prefill_apply_ns;
    uint64_t phase_transition_ns;
    uint64_t measurement_validation_ns;
    uint64_t measurement_apply_ns;
    uint64_t gc_batch_ns;
    uint64_t gc_batch_calls;
    uint64_t gc_victim_selection_inclusive_ns;
    uint64_t gc_victim_selection_calls;
    uint64_t gc_candidate_scans;
    // Kept in timing JSON for backward-compatible comparisons. GC
    uint64_t gc_perform_ns;
    uint64_t gc_migration_ns;
    uint64_t gc_release_ns;
    uint64_t gc_invariant_ns;
    uint64_t gc_victims_reclaimed;

    SimulatorTiming();
};

struct SimulatorCounters {
    uint64_t host_writes;
    uint64_t migration_writes;
    uint64_t gc_writes;
    uint64_t invalidated_pages;
    uint64_t live_pages;
};

Config parse_arguments(int argc, char* argv[]);

class Simulator {
public:
    explicit Simulator(const Config& config);
    ~Simulator();

    void process_prefill_batch(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length);
    uint64_t process_prefill_union_batch(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length);
    void begin_measurement(uint64_t expected_prefill_wss);
    void begin_gc_exposure_measurement();
    void record_ru_event(unsigned kind, uint64_t volume, uint64_t lba, uint64_t length);
    void process_measurement_batch(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length);
    void process_online_host_batch(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length);
    void process_migration_batch(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length);
    void invalidate_batch(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length);
    void finish_external_invalidation_batch();
    void save_checkpoint(
        const std::string& path,
        const std::string& live_pages_path = std::string(),
        const std::string& live_counts_layout_path = std::string(),
        const std::string& live_counts_output_path = std::string()) const;
    void load_checkpoint(const std::string& path);
    void write_live_pages(const std::string& path) const;
    void write_live_counts(
        const std::string& layout_path,
        const std::string& output_path) const;
    SimulatorCounters counters() const;
    void finish_and_print();
    const SimulatorTiming& timing() const;

private:

    Config config_;
    uint32_t segment_count_;
    uint32_t open_stream_count_;
    std::vector<SegmentMeta> segments_;
    std::vector<uint64_t> physical_slots_;
    std::vector<uint32_t> free_segment_ids_;
    std::vector<uint32_t> sealed_segment_ids_;
    std::vector<uint32_t> dirty_segment_ids_;
    std::vector<uint32_t> open_segment_ids_;
    // Allocated only for adaptive policies.  Keeping this out of SegmentMeta
    // preserves the old-policy in-memory structure and checkpoint-v2 peak.
    std::vector<uint64_t> adaptive_unit_stamp_;
    GroupManager group_manager_;

    // All page maps keep the same 70% load contract without power-of-two
    // rounding.  At production geometry the rounded empty tail and the
    // old/new arrays held during a late rehash otherwise dominate worker RSS.
    FlatHashMap<uint64_t, BasicBlockInfo, false> basic_metadata_;
    FlatHashMap<uint64_t, SepBITBlockInfo, false> sepbit_metadata_;
    FlatHashMap<uint64_t, AdaptiveBlockInfo, false> adaptive_metadata_;

    std::unique_ptr<ssd_policy::minos::Policy> minos_policy_;
    std::string minos_source_sha256_;

    size_t rr_cursor_;
    uint64_t logical_timestamp_;
    uint64_t user_writes_;
    uint64_t migration_writes_;
    uint64_t gc_writes_;
    uint64_t invalidated_pages_;
    uint64_t gc_count_;
    uint64_t prefill_writes_;
    uint64_t trigger_checks_;
    uint64_t percent_trigger_segments_;
    uint64_t default_trigger_segments_;
    uint64_t policy_gc_target_segments_;
    uint64_t gc_trigger_segments_;
    uint64_t migration_reserve_segments_;
    uint64_t wss_safety_reserve_segments_;
    uint64_t max_admissible_wss_blocks_;
    uint64_t minimum_free_segments_;
    uint64_t gc_threshold_unmet_count_;
    bool in_gc_;
    bool gc_deferred_;
    uint64_t pending_rewrite_vba_;
    uint64_t deferred_gc_checks_;
    bool prefill_protocol_seen_;
    bool measurement_phase_started_;
    uint64_t expected_prefill_wss_;
    uint64_t sepgc_host_stream_appends_;
    uint64_t sepgc_gc_stream_appends_;
    uint64_t sepbit_first_write_class2_count_;

    std::vector<uint64_t> class1_lifespans_;
    double avg_segment_lifespan_;

    uint64_t peak_metadata_bytes_;
    size_t last_metadata_capacity_;
    mutable SimulatorTiming timing_;
    std::unique_ptr<GCMechanismDiagnostics> gc_mechanism_diagnostics_;
    std::unique_ptr<GCExposureDiagnostics> gc_exposure_diagnostics_;
    std::unique_ptr<RULifecycleDiagnostics> ru_diagnostics_;
    std::unique_ptr<AdaptiveMechanismDiagnostics> adaptive_mechanism_diagnostics_;

    void validate_config_and_initialize();
    uint64_t segment_base(uint32_t segment_id) const;
    void open_new_segment(uint32_t open_slot);
    void seal_open_segment(uint32_t open_slot, bool schedule_gc);
    uint64_t append_to_open(
        uint32_t open_slot,
        uint64_t vba,
        bool schedule_gc_after_seal);
    void maybe_seal_after_metadata_update(
        uint32_t open_slot,
        bool schedule_gc);
    bool invalidate_old_location(uint64_t vba, uint64_t old_pba);
    uint32_t select_basic_user_open_slot(uint64_t vba);
    uint32_t select_basic_gc_open_slot(uint64_t vba);
    uint32_t select_sepbit_user_slot(const SepBITBlockInfo& info) const;
    uint32_t select_sepbit_gc_slot(
        uint64_t vba,
        const SepBITBlockInfo& info) const;
    bool metadata_contains(uint64_t vba) const;
    void enforce_wss_admission(uint64_t vba) const;
    void enforce_deferred_host_seal_safety(uint32_t open_slot);
    void process_user_write(uint64_t vba);
    uint64_t metadata_pba(uint64_t vba) const;
    void migrate_gc_block(uint64_t vba, uint64_t old_pba);

    uint64_t allocatable_blocks() const;
    uint32_t select_victim();
    bool adaptive_victim_precedes(
        ssd_policy::VictimRule rule, uint32_t candidate_id, uint32_t incumbent_id,
        uint64_t policy_clock) const;
    void record_sepbit_class1_gc(const SegmentMeta& victim);
    void remove_sealed_segment(uint32_t segment_id);
    void mark_segment_dirty(uint32_t segment_id);
    void remove_dirty_segment(uint32_t segment_id);
    void release_victim(uint32_t victim_id);
    void perform_gc(uint32_t victim_id);
    void run_gc_batch(
        uint64_t host_reopen_reserve);
    bool gc_required() const;

    size_t active_metadata_size() const;
    size_t active_metadata_capacity() const;
    size_t metadata_reserve_entries(uint64_t observed_entries = 0) const;
    uint64_t active_metadata_bytes() const;
    uint64_t current_metadata_estimate() const;
    void update_peak_metadata_estimate();
    void note_metadata_capacity_change();
    void check_invariants(bool full_physical_check) const;
    void validate_metadata_entry(uint64_t vba, uint64_t pba) const;
    uint64_t validate_batch_and_first_vba(
        uint64_t disk_num,
        uint64_t lba,
        uint64_t length) const;
    void process_prefill_write(uint64_t vba);
    void process_online_write(uint64_t vba, bool migration);
    void invalidate_external(uint64_t vba);
    ssd_policy::AdaptiveGroupPolicy* adaptive_policy();
    const ssd_policy::AdaptiveGroupPolicy* adaptive_policy() const;
    ssd_policy::AdaptivePlacement place_adaptive_prefill(uint64_t vba);
    ssd_policy::AdaptivePlacement place_adaptive_ingress(
        uint64_t vba, bool migration, const AdaptiveBlockInfo& info);
    ssd_policy::AdaptivePlacement relocate_adaptive_page(
        uint64_t vba, uint64_t old_pba, const AdaptiveBlockInfo& info);
    void finish_adaptive_ingress();
    const std::vector<uint32_t>& adaptive_sealed_units() const;
};

}  // namespace wasp

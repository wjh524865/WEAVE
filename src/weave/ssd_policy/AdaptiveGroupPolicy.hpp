#pragma once

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace wasp {
namespace ssd_policy {

static const uint32_t INVALID_ADAPTIVE_GROUP =
    std::numeric_limits<uint32_t>::max();

enum class AdaptiveIngressKind : uint8_t {
    Prefill = 0,
    UserWrite = 1,
    Migration = 2,
};

enum class ReclaimReason : uint8_t {
    SpacePressure = 0,
};

// Per-page policy state carried by the simulator's exact metadata.  Fields
// a policy does not use stay zero.
struct AdaptivePageState {
    uint32_t group;
    uint32_t gc_count;
    uint32_t category;  // Virtual stream that owns the current version.
    uint32_t flags;
    uint32_t frequency_epoch;
    uint8_t frequency_bits;  // Previous user virtual stream.
    uint8_t reserved_policy;
    uint64_t first_ingress;  // Last user write on the user-write clock.
    uint64_t last_ingress;

    AdaptivePageState()
        : group(0), gc_count(0), category(0), flags(0), frequency_epoch(0),
          frequency_bits(0), reserved_policy(0), first_ingress(0),
          last_ingress(0) {}
};

struct PreviousPageView {
    bool present;
    uint32_t group;
    // Policy-selected unit-age clock at the previous copy's open/seal event,
    // or UINT64_MAX while a seal-stamped unit is still open.
    uint64_t unit_stamp;
    AdaptivePageState policy_state;

    PreviousPageView() : present(false), group(0), unit_stamp(0) {}
};

struct IngressPageView {
    AdaptiveIngressKind kind;
    uint64_t vba;
    uint64_t ingress_clock;
    // Project host-write clock after the current event.  Prefill and migration
    // leave it unchanged; a user write advances it by one.
    uint64_t host_writes;
    // Device GC writes completed before this ingress.  This lets an adaptive
    // policy evaluate its own rolling WAF without changing project accounting.
    uint64_t gc_writes;
    uint64_t unit_clock;  // Device user-write clock.
    PreviousPageView previous;
    // Sealed units per active group at the time of the event.
    const std::vector<uint32_t>* sealed_units;

    IngressPageView()
        : kind(AdaptiveIngressKind::Prefill), vba(0), ingress_clock(0), host_writes(0),
          gc_writes(0),
          unit_clock(0),
          sealed_units(NULL) {}
};

struct AdaptivePlacement {
    uint32_t group;
    AdaptivePageState page_state;

    AdaptivePlacement() : group(0) {}
};

struct GcPageView {
    uint64_t vba;
    uint64_t ingress_clock;
    uint32_t source_group;
    uint64_t source_unit_stamp;
    uint64_t unit_clock;
    AdaptivePageState policy_state;
    const std::vector<uint32_t>* sealed_units;

    GcPageView()
        : vba(0), ingress_clock(0), source_group(0),
          source_unit_stamp(0), unit_clock(0), sealed_units(NULL) {}
};

struct VictimCandidateView {
    uint64_t segment_id;
    uint32_t group;
    uint64_t unit_stamp;
    uint64_t valid_pages;
    uint64_t total_pages;

    VictimCandidateView()
        : segment_id(0), group(0), unit_stamp(0), valid_pages(0), total_pages(0) {}
};

struct GroupRuntimeView {
    uint64_t total_usable_segments;
    uint64_t unit_clock;
    std::vector<uint64_t> sealed_segments;
    std::vector<uint64_t> oldest_unit_stamp;

    GroupRuntimeView() : total_usable_segments(0), unit_clock(0) {}
};

enum class VictimRule : uint8_t {
    // Oldest sealed unit first (FIFO queue).
    OldestSealed = 0,
    // Highest invalid/live * sqrt(age on the strategy's unit clock); empty units first.
    CostBenefit = 1,
    // Fewest valid pages first.
    FewestValid = 2,
    // Classical CB from the MINOS paper: invalid/live * age.
    CostBenefitLinear = 3,
};

// Candidate set and ranking for one victim.  `first_group` equal to
// INVALID_ADAPTIVE_GROUP means that no sealed unit is currently eligible.
struct VictimSelection {
    uint32_t first_group;
    uint32_t last_group;
    VictimRule rule;

    VictimSelection()
        : first_group(INVALID_ADAPTIVE_GROUP), last_group(INVALID_ADAPTIVE_GROUP),
          rule(VictimRule::OldestSealed) {}
    VictimSelection(uint32_t first, uint32_t last, VictimRule victim_rule)
        : first_group(first), last_group(last), rule(victim_rule) {}
};

class AdaptiveGroupPolicy {
public:
    virtual ~AdaptiveGroupPolicy() {}

    virtual const char* name() const = 0;
    virtual uint32_t max_frontiers() const = 0;
    virtual uint64_t ingress_clock() const = 0;
    // Bind artifact logical-capacity timers to the exact prefilled WSS at the
    // M boundary. Construction only has the larger admission ceiling E.
    virtual void begin_measurement(uint64_t logical_pages) = 0;
    // Unit ages start when a unit is opened (true) or sealed (false); the
    // simulator records the policy clock at that moment as the unit stamp.
    virtual bool stamps_units_at_open() const = 0;
    virtual AdaptivePlacement place(const IngressPageView& input) = 0;
    virtual AdaptivePlacement relocate(const GcPageView& input) = 0;
    virtual VictimSelection choose_victim(const GroupRuntimeView& groups) const = 0;
    virtual void observe_victim(
        const VictimCandidateView& victim,
        uint64_t copied_pages,
        ReclaimReason reason) = 0;
    // External delete/discard has no replacement write. Policies that model
    // invalidation histories can observe the retiring copy here; the default
    // keeps existing adaptive policies byte-for-byte unchanged.
    virtual void observe_invalidation(const AdaptivePageState& page) {
        (void)page;
    }
    virtual std::string state_summary() const = 0;
};

}  // namespace ssd_policy
}  // namespace wasp

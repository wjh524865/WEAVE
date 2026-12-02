#include "VictimPolicy.hpp"

#include <cstddef>
#include <limits>

namespace wasp {
namespace ssd_policy {
namespace {

long double cost_benefit_score(const wasp_ssd_victim_view& victim,
                               uint64_t logical_timestamp) {
    const uint32_t live = victim.blocks - victim.invalid_blocks;
    return live == 0
        ? std::numeric_limits<long double>::infinity()
        : static_cast<long double>(logical_timestamp - victim.seal_timestamp) *
              static_cast<long double>(victim.invalid_blocks) /
              static_cast<long double>(live);
}

class GreedyVictim final : public VictimPolicy {
public:
    int precedes(const wasp_ssd_victim_view& candidate,
                 const wasp_ssd_victim_view& incumbent,
                 uint64_t) const override {
        return candidate.invalid_blocks > incumbent.invalid_blocks ||
            (candidate.invalid_blocks == incumbent.invalid_blocks &&
             candidate.id < incumbent.id);
    }
};

class FIFOVictim final : public VictimPolicy {
public:
    int precedes(const wasp_ssd_victim_view& candidate,
                 const wasp_ssd_victim_view& incumbent,
                 uint64_t) const override {
        return candidate.seal_timestamp < incumbent.seal_timestamp ||
            (candidate.seal_timestamp == incumbent.seal_timestamp &&
             candidate.id < incumbent.id);
    }
};

class CostBenefitVictim final : public VictimPolicy {
public:
    int precedes(const wasp_ssd_victim_view& candidate,
                 const wasp_ssd_victim_view& incumbent,
                 uint64_t logical_timestamp) const override {
        const uint32_t candidate_live =
            candidate.blocks - candidate.invalid_blocks;
        const uint32_t incumbent_live =
            incumbent.blocks - incumbent.invalid_blocks;
        if (candidate_live == 0 || incumbent_live == 0) {
            return candidate_live != incumbent_live
                ? candidate_live == 0
                : candidate.id < incumbent.id;
        }
        const unsigned __int128 candidate_cross =
            static_cast<unsigned __int128>(
                logical_timestamp - candidate.seal_timestamp) *
            candidate.invalid_blocks * incumbent_live;
        const unsigned __int128 incumbent_cross =
            static_cast<unsigned __int128>(
                logical_timestamp - incumbent.seal_timestamp) *
            incumbent.invalid_blocks * candidate_live;
        const unsigned __int128 maximum =
            ~static_cast<unsigned __int128>(0);
        if (incumbent_cross <= maximum / 2 &&
            candidate_cross > incumbent_cross * 2U) {
            return 1;
        }
        if (candidate_cross <= maximum / 2 &&
            incumbent_cross > candidate_cross * 2U) {
            return 0;
        }
        // Preserve the historical floating expression for close scores.
        const long double candidate_score =
            cost_benefit_score(candidate, logical_timestamp);
        const long double incumbent_score =
            cost_benefit_score(incumbent, logical_timestamp);
        return candidate_score > incumbent_score ||
            (candidate_score == incumbent_score &&
             candidate.id < incumbent.id);
    }
};

const GreedyVictim kGreedy;
const FIFOVictim kFIFO;
const CostBenefitVictim kCostBenefit;
const VictimPolicy* const kPolicies[] = {
    &kGreedy,
    &kFIFO,
    &kCostBenefit,
};

bool victim_view_valid(const wasp_ssd_victim_view* victim,
                       uint64_t logical_timestamp) {
    return victim && victim->blocks && victim->invalid_blocks &&
        victim->invalid_blocks <= victim->blocks &&
        victim->seal_timestamp <= logical_timestamp;
}

}  // namespace

const VictimPolicy* victim_policy(enum wasp_ssd_gc kind) {
    const int index = static_cast<int>(kind);
    if (index < 0 ||
        static_cast<size_t>(index) >= sizeof(kPolicies) / sizeof(kPolicies[0])) {
        return NULL;
    }
    return kPolicies[index];
}

int precedes_with_static_dispatch(
    enum wasp_ssd_gc kind,
    const wasp_ssd_victim_view& candidate,
    const wasp_ssd_victim_view& incumbent,
    uint64_t logical_timestamp) {
    // Candidate scans are also a hot path. The switch only selects an
    // implementation; all comparison logic remains in the policy classes.
    switch (kind) {
    case WASP_SSD_GREEDY:
        return kGreedy.precedes(candidate, incumbent, logical_timestamp);
    case WASP_SSD_FIFO:
        return kFIFO.precedes(candidate, incumbent, logical_timestamp);
    case WASP_SSD_COST_BENEFIT:
        return kCostBenefit.precedes(
            candidate, incumbent, logical_timestamp);
    }
    return -1;
}

}  // namespace ssd_policy
}  // namespace wasp

extern "C" {

int wasp_ssd_victim_policy_valid(wasp_ssd_gc policy) {
    return wasp::ssd_policy::victim_policy(policy) != NULL;
}

int wasp_ssd_victim_precedes(
    wasp_ssd_gc policy,
    const wasp_ssd_victim_view* candidate,
    const wasp_ssd_victim_view* incumbent,
    uint64_t logical_timestamp) {
    if (!wasp_ssd_victim_policy_valid(policy) ||
        !wasp::ssd_policy::victim_view_valid(candidate, logical_timestamp) ||
        !wasp::ssd_policy::victim_view_valid(incumbent, logical_timestamp)) {
        return -1;
    }
    return wasp::ssd_policy::precedes_with_static_dispatch(
        policy, *candidate, *incumbent, logical_timestamp);
}

}  // extern "C"

#include "PlacementPolicy.hpp"

#include "../foundation/cpp/FlatHashMap.hpp"

#include <cstddef>
#include <cmath>
#include <cstring>
#include <limits>

namespace wasp {
namespace ssd_policy {
namespace {

class RoundRobinPlacement final : public PlacementPolicy {
public:
    bool supports_stream_count(uint32_t streams) const override {
        return streams > 0;
    }

    uint32_t choose_stream(const PlacementDecision& decision) const override {
        if (!decision.round_robin_cursor ||
            *decision.round_robin_cursor >= decision.streams) {
            return UINT32_MAX;
        }
        const uint32_t slot =
            static_cast<uint32_t>(*decision.round_robin_cursor);
        ++*decision.round_robin_cursor;
        if (*decision.round_robin_cursor == decision.streams) {
            *decision.round_robin_cursor = 0;
        }
        return slot;
    }

    uint8_t stream_class(uint32_t, uint32_t) const override { return 0; }
};

class HashPlacement final : public PlacementPolicy {
public:
    bool supports_stream_count(uint32_t streams) const override {
        return streams > 0;
    }

    uint32_t choose_stream(const PlacementDecision& decision) const override {
        return static_cast<uint32_t>(
            wasp_foundation_detail::mix_hash64(decision.identity) %
            decision.streams);
    }

    uint8_t stream_class(uint32_t, uint32_t) const override { return 0; }
};

class SepGCPlacement final : public PlacementPolicy {
public:
    bool supports_stream_count(uint32_t streams) const override {
        return streams == 2;
    }

    uint32_t choose_stream(const PlacementDecision& decision) const override {
        return decision.is_gc ? 1 : 0;
    }

    uint8_t stream_class(uint32_t streams, uint32_t stream) const override {
        return streams == 2 && stream < streams
            ? static_cast<uint8_t>(stream + 1) : UINT8_MAX;
    }
};

class SepBITPlacement final : public PlacementPolicy {
public:
    bool supports_stream_count(uint32_t streams) const override {
        return streams == 6;
    }

    uint32_t choose_stream(const PlacementDecision& decision) const override {
        if (std::isnan(decision.average_lifespan) ||
            decision.average_lifespan < 0 ||
            (decision.last_user_write_timestamp != UINT64_MAX &&
             decision.last_user_write_timestamp > decision.logical_timestamp)) {
            return UINT32_MAX;
        }
        if (!decision.is_gc) {
            if (decision.last_user_write_timestamp == UINT64_MAX) {
                return 1;
            }
            return static_cast<double>(decision.logical_timestamp -
                                       decision.last_user_write_timestamp) <
                           decision.average_lifespan
                ? 0
                : 1;
        }
        if (decision.origin_class == 0 || decision.origin_class > 6) {
            return UINT32_MAX;
        }
        if (decision.origin_class == 1 || decision.origin_class == 3) {
            return 2;
        }
        const uint64_t lifespan =
            decision.last_user_write_timestamp == UINT64_MAX
            ? UINT64_MAX
            : decision.logical_timestamp -
                  decision.last_user_write_timestamp;
        if (std::isinf(decision.average_lifespan) ||
            static_cast<double>(lifespan) <
                4.0 * decision.average_lifespan) {
            return 3;
        }
        if (static_cast<double>(lifespan) <
            16.0 * decision.average_lifespan) {
            return 4;
        }
        return 5;
    }

    uint8_t stream_class(uint32_t streams, uint32_t stream) const override {
        return streams == 6 && stream < streams
            ? static_cast<uint8_t>(stream + 1) : UINT8_MAX;
    }
};

const RoundRobinPlacement kRoundRobin;
const HashPlacement kHash;
const SepGCPlacement kSepGC;
const SepBITPlacement kSepBIT;
const PlacementPolicy* const kPolicies[] = {
    &kRoundRobin,
    &kHash,
    &kSepGC,
    &kSepBIT,
};

}  // namespace

const PlacementPolicy* placement_policy(enum wasp_ssd_placement kind) {
    const int index = static_cast<int>(kind);
    if (index < 0 ||
        static_cast<size_t>(index) >= sizeof(kPolicies) / sizeof(kPolicies[0])) {
        return NULL;
    }
    return kPolicies[index];
}

uint32_t choose_stream_with_static_dispatch(
    enum wasp_ssd_placement kind,
    const PlacementDecision& decision) {
    // This adapter is on every append. Keep policy implementations behind the
    // common interface, but dispatch to their concrete type here so C++11 can
    // inline the chosen method instead of paying a virtual call per page.
    switch (kind) {
    case WASP_SSD_ROUND_ROBIN:
        return kRoundRobin.supports_stream_count(decision.streams)
            ? kRoundRobin.choose_stream(decision) : UINT32_MAX;
    case WASP_SSD_HASH_BASED:
        return kHash.supports_stream_count(decision.streams)
            ? kHash.choose_stream(decision) : UINT32_MAX;
    case WASP_SSD_SEPGC:
        return kSepGC.supports_stream_count(decision.streams)
            ? kSepGC.choose_stream(decision) : UINT32_MAX;
    case WASP_SSD_SEPBIT:
        return kSepBIT.supports_stream_count(decision.streams)
            ? kSepBIT.choose_stream(decision) : UINT32_MAX;
    }
    return UINT32_MAX;
}

}  // namespace ssd_policy
}  // namespace wasp

extern "C" {

int wasp_ssd_placement_policy_valid(wasp_ssd_placement placement,
                                    uint32_t streams) {
    const wasp::ssd_policy::PlacementPolicy* policy =
        wasp::ssd_policy::placement_policy(placement);
    return policy && policy->supports_stream_count(streams);
}

uint8_t wasp_ssd_placement_stream_class(
    wasp_ssd_placement placement,
    uint32_t streams,
    uint32_t stream) {
    const wasp::ssd_policy::PlacementPolicy* policy =
        wasp::ssd_policy::placement_policy(placement);
    if (!policy || !policy->supports_stream_count(streams) ||
        stream >= streams) {
        return UINT8_MAX;
    }
    return policy->stream_class(streams, stream);
}

uint32_t wasp_ssd_placement_choose_stream(
    wasp_ssd_placement placement,
    uint32_t streams,
    uint64_t identity,
    uint64_t* rr_cursor,
    uint64_t logical_timestamp,
    uint64_t last_user_write_timestamp,
    uint8_t origin_class,
    int is_gc,
    double average_lifespan) {
    const wasp::ssd_policy::PlacementDecision decision = {
        streams,
        identity,
        rr_cursor,
        logical_timestamp,
        last_user_write_timestamp,
        origin_class,
        is_gc != 0,
        average_lifespan,
    };
    return wasp::ssd_policy::choose_stream_with_static_dispatch(
        placement, decision);
}

void wasp_ssd_sepbit_init(wasp_ssd_sepbit_state* state) {
    if (state) {
        std::memset(state, 0, sizeof(*state));
        state->average_lifespan = std::numeric_limits<double>::infinity();
    }
}

int wasp_ssd_sepbit_observe_reclaim(
    wasp_ssd_sepbit_state* state,
    const wasp_ssd_reclaim_observation* observation,
    uint64_t logical_timestamp) {
    if (!state || !observation || state->sample_count >= 16 ||
        std::isnan(state->average_lifespan) || state->average_lifespan < 0) {
        return -1;
    }
    if (observation->class_id != 1 ||
        observation->creation_timestamp == UINT64_MAX) {
        return 0;
    }
    if (observation->creation_timestamp > logical_timestamp) {
        return -1;
    }
    state->class1_lifespans[state->sample_count++] =
        logical_timestamp - observation->creation_timestamp;
    if (state->sample_count != 16) {
        return 0;
    }
    uint64_t sum = 0;
    for (uint32_t index = 0; index < state->sample_count; ++index) {
        sum += state->class1_lifespans[index];
    }
    state->average_lifespan =
        static_cast<double>(sum) / static_cast<double>(state->sample_count);
    state->sample_count = 0;
    return 1;
}

}  // extern "C"

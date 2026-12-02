#pragma once

#include "PlacementPolicy.h"

namespace wasp {
namespace ssd_policy {

struct PlacementDecision {
    uint32_t streams;
    uint64_t identity;
    uint64_t* round_robin_cursor;
    uint64_t logical_timestamp;
    uint64_t last_user_write_timestamp;
    uint8_t origin_class;
    bool is_gc;
    double average_lifespan;
};

class PlacementPolicy {
public:
    virtual ~PlacementPolicy() {}
    virtual bool supports_stream_count(uint32_t streams) const = 0;
    virtual uint32_t choose_stream(const PlacementDecision& decision) const = 0;
    virtual uint8_t stream_class(uint32_t streams, uint32_t stream) const = 0;
};

/* Returns one immutable implementation singleton, or NULL for an unknown ID. */
const PlacementPolicy* placement_policy(enum wasp_ssd_placement kind);

}  // namespace ssd_policy
}  // namespace wasp

#pragma once

#include "VictimPolicy.h"

namespace wasp {
namespace ssd_policy {

class VictimPolicy {
public:
    virtual ~VictimPolicy() {}
    virtual int precedes(const wasp_ssd_victim_view& candidate,
                         const wasp_ssd_victim_view& incumbent,
                         uint64_t logical_timestamp) const = 0;
};

/* Returns one immutable implementation singleton, or NULL for an unknown ID. */
const VictimPolicy* victim_policy(enum wasp_ssd_gc kind);

}  // namespace ssd_policy
}  // namespace wasp

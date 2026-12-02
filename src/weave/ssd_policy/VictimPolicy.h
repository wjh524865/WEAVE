#ifndef WASP_SSD_VICTIM_POLICY_H
#define WASP_SSD_VICTIM_POLICY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

enum wasp_ssd_gc {
    WASP_SSD_GREEDY = 0,
    WASP_SSD_FIFO = 1,
    WASP_SSD_COST_BENEFIT = 2
};

struct wasp_ssd_victim_view {
    uint32_t id;
    uint32_t blocks;
    uint32_t invalid_blocks;
    uint64_t seal_timestamp;
};

int wasp_ssd_victim_policy_valid(enum wasp_ssd_gc policy);

/* Views must describe sealed, positive-garbage candidates; blocks is the
 * reclaim-unit data capacity. Return 1 if candidate wins, 0 otherwise, -1 for
 * invalid input. Equal scores use the lower stable band ID.
 */
int wasp_ssd_victim_precedes(
    enum wasp_ssd_gc policy,
    const struct wasp_ssd_victim_view *candidate,
    const struct wasp_ssd_victim_view *incumbent,
    uint64_t logical_timestamp);

#ifdef __cplusplus
}
#endif
#endif

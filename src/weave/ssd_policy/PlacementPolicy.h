#ifndef WASP_SSD_PLACEMENT_POLICY_H
#define WASP_SSD_PLACEMENT_POLICY_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* All stream IDs are zero-based; SepBIT's published class IDs are one-based. */
enum wasp_ssd_placement {
    WASP_SSD_ROUND_ROBIN = 0,
    WASP_SSD_HASH_BASED = 1,
    WASP_SSD_SEPGC = 2,
    WASP_SSD_SEPBIT = 3
};

/* Backends persist these fields explicitly, not the compiler's struct layout. */
struct wasp_ssd_sepbit_state {
    uint64_t class1_lifespans[16];
    uint32_t sample_count;
    double average_lifespan;
};

/* Only the placement policy consumes this post-reclaim observation. */
struct wasp_ssd_reclaim_observation {
    uint64_t creation_timestamp;
    uint8_t class_id;
};

int wasp_ssd_placement_policy_valid(enum wasp_ssd_placement placement,
                                    uint32_t streams);

/* Return the persisted one-based class for a stream, or zero when the policy
 * does not assign stream classes. UINT8_MAX denotes invalid input. */
uint8_t wasp_ssd_placement_stream_class(
    enum wasp_ssd_placement placement,
    uint32_t streams,
    uint32_t stream);

/* Caller serializes decisions per device and advances its own logical clock.
 * W and inter-device M select the host path; only internal GC sets is_gc.
 * UINT64_MAX denotes no preceding host write. Returns UINT32_MAX on invalid
 * inputs. Only round-robin changes rr_cursor; no logical/physical mapping is
 * owned by this library. Identity must remain the original global VBA.
 */
uint32_t wasp_ssd_placement_choose_stream(
    enum wasp_ssd_placement placement,
    uint32_t streams,
    uint64_t identity,
    uint64_t *rr_cursor,
    uint64_t logical_timestamp,
    uint64_t last_user_write_timestamp,
    uint8_t origin_class,
    int is_gc,
    double average_lifespan);

void wasp_ssd_sepbit_init(struct wasp_ssd_sepbit_state *state);

/* Observe one reclaimed class-1 band. Returns 1 after a 16-sample update,
 * 0 for no update, -1 for invalid state. Does not advance logical time.
 */
int wasp_ssd_sepbit_observe_reclaim(
    struct wasp_ssd_sepbit_state *state,
    const struct wasp_ssd_reclaim_observation *observation,
    uint64_t logical_timestamp);

#ifdef __cplusplus
}
#endif
#endif

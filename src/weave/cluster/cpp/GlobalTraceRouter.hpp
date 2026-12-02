#ifndef WASP_CLUSTER_GLOBAL_TRACE_ROUTER_HPP
#define WASP_CLUSTER_GLOBAL_TRACE_ROUTER_HPP

#include <cstdint>
#include <string>

namespace wasp_cluster {

struct GlobalTraceRouterConfig {
    std::string trace_path;
    std::string binary_trace_path;
    std::string binary_burst_path;
    std::uint64_t byte_offset;
    std::uint64_t record_index;
    std::uint64_t start_timestamp_us;
    std::uint64_t end_timestamp_us;
    std::string routing_input_path;
    std::string output_directory;
    std::string stats_output_path;
    std::string admissions_output_path;
    std::string temporal_output_path;
    std::string burst_output_path;
    std::uint64_t bucket_us;
    std::uint64_t progress_every_records;
    bool emit_events;
    bool emit_timestamps;
    bool emit_burst;
    bool drop_unassigned;
    bool allow_replicated_owners;
    bool prepare_binary_cache;

    GlobalTraceRouterConfig();
};

void route_global_trace_epoch(const GlobalTraceRouterConfig& config);
void prepare_global_trace_binary_cache(const GlobalTraceRouterConfig& config);

}  // namespace wasp_cluster

#endif

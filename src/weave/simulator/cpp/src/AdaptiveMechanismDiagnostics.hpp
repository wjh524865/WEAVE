#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace wasp {

// Optional MINOS instrumentation: ingress placement, GC copy flows, victim
// ages and final physical-stream occupancy. Observation never changes routing.
class AdaptiveMechanismDiagnostics {
public:
    AdaptiveMechanismDiagnostics(
        const std::string& output_path,
        const std::string& policy_name,
        uint32_t maximum_groups);

    // A host or migration write placed into `group`.
    void record_ingress(uint32_t group, bool user_write);
    // A GC copy moving a surviving page from `source_group` to `target_group`,
    // carrying how many times that page had already been relocated.
    void record_relocation(
        uint32_t source_group,
        uint32_t target_group,
        uint32_t previous_gc_count);
    // One reclaimed unit: its group, live/erased pages and seal age.
    void record_victim(
        uint32_t group,
        uint64_t live_pages,
        uint64_t erased_pages,
        uint64_t seal_age_pages);
    // End-of-run occupancy, so group sizes can be read next to their traffic.
    void record_final_occupancy(
        const std::vector<uint64_t>& sealed_units,
        const std::vector<uint64_t>& quotas);
    void begin_measurement();
    void write_result(
        uint64_t host_write_pages,
        uint64_t gc_write_pages,
        const std::string& policy_state) const;

private:
    static const uint32_t AGE_BUCKETS = 65;
    // Relocation counts beyond this are folded into the last bucket.
    static const uint32_t GC_COUNT_BUCKETS = 9;

    struct GroupStats {
        uint64_t host_pages;
        uint64_t migration_pages;
        uint64_t gc_in_pages;
        uint64_t gc_out_pages;
        uint64_t victims;
        uint64_t copied_pages;
        uint64_t erased_pages;
        std::vector<uint64_t> seal_age_log2_hist;
        // Copies out of this group by how often the page moved before.
        std::vector<uint64_t> relocation_count_hist;

        GroupStats();
    };

    struct View {
        std::vector<GroupStats> groups;
        // flow[source * maximum_groups + target] relocated pages.
        std::vector<uint64_t> flow;

        View();
    };

    void accumulate(View* view, uint32_t group) const;
    void write_view(std::ostream& output, const View& view) const;

    std::string output_path_;
    std::string policy_name_;
    uint32_t maximum_groups_;
    View full_;
    View measurement_;
    std::vector<uint64_t> final_sealed_units_;
    std::vector<uint64_t> final_quotas_;
    bool measuring_;
};

}  // namespace wasp

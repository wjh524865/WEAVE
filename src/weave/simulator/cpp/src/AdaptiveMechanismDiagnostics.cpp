#include "AdaptiveMechanismDiagnostics.hpp"

#include <fstream>
#include <iomanip>
#include <ostream>
#include <stdexcept>

namespace wasp {

namespace {

uint32_t age_bucket(uint64_t age, uint32_t buckets) {
    uint32_t bucket = 0;
    while (age > 1 && bucket + 1 < buckets) {
        age >>= 1;
        ++bucket;
    }
    return bucket;
}

void write_u64_vector(std::ostream& output, const std::vector<uint64_t>& values) {
    output << '[';
    for (size_t index = 0; index < values.size(); ++index) {
        if (index) {
            output << ',';
        }
        output << values[index];
    }
    output << ']';
}

}  // namespace

AdaptiveMechanismDiagnostics::GroupStats::GroupStats()
    : host_pages(0), migration_pages(0), gc_in_pages(0), gc_out_pages(0),
      victims(0), copied_pages(0), erased_pages(0),
      seal_age_log2_hist(AGE_BUCKETS, 0),
      relocation_count_hist(GC_COUNT_BUCKETS, 0) {}

AdaptiveMechanismDiagnostics::View::View()
    : groups(), flow() {}

AdaptiveMechanismDiagnostics::AdaptiveMechanismDiagnostics(
    const std::string& output_path,
    const std::string& policy_name,
    uint32_t maximum_groups)
    : output_path_(output_path), policy_name_(policy_name),
      maximum_groups_(maximum_groups), full_(), measurement_(),
      final_sealed_units_(), final_quotas_(), measuring_(false) {
    if (output_path_.empty() || policy_name_.empty() || maximum_groups_ == 0) {
        throw std::invalid_argument("invalid adaptive mechanism diagnostic configuration");
    }
    full_.groups.resize(maximum_groups_);
    measurement_.groups.resize(maximum_groups_);
    const size_t cells = static_cast<size_t>(maximum_groups_) * maximum_groups_;
    full_.flow.assign(cells, 0);
    measurement_.flow.assign(cells, 0);
}

void AdaptiveMechanismDiagnostics::accumulate(View* view, uint32_t group) const {
    if (view == NULL || group >= maximum_groups_) {
        throw std::logic_error("adaptive diagnostic group is out of range");
    }
}

void AdaptiveMechanismDiagnostics::record_ingress(uint32_t group, bool user_write) {
    accumulate(&full_, group);
    View* views[2] = {&full_, measuring_ ? &measurement_ : NULL};
    for (uint32_t index = 0; index < 2; ++index) {
        if (views[index] == NULL) {
            continue;
        }
        GroupStats& stats = views[index]->groups[group];
        if (user_write) {
            ++stats.host_pages;
        } else {
            ++stats.migration_pages;
        }
    }
}

void AdaptiveMechanismDiagnostics::record_relocation(
    uint32_t source_group,
    uint32_t target_group,
    uint32_t previous_gc_count) {
    accumulate(&full_, source_group);
    accumulate(&full_, target_group);
    const uint32_t bucket = previous_gc_count < GC_COUNT_BUCKETS
        ? previous_gc_count : GC_COUNT_BUCKETS - 1;
    const size_t cell =
        static_cast<size_t>(source_group) * maximum_groups_ + target_group;
    View* views[2] = {&full_, measuring_ ? &measurement_ : NULL};
    for (uint32_t index = 0; index < 2; ++index) {
        if (views[index] == NULL) {
            continue;
        }
        View& view = *views[index];
        ++view.groups[source_group].gc_out_pages;
        ++view.groups[source_group].relocation_count_hist[bucket];
        ++view.groups[target_group].gc_in_pages;
        ++view.flow[cell];
    }
}

void AdaptiveMechanismDiagnostics::record_victim(
    uint32_t group,
    uint64_t live_pages,
    uint64_t erased_pages,
    uint64_t seal_age_pages) {
    accumulate(&full_, group);
    if (live_pages > erased_pages) {
        throw std::logic_error("adaptive diagnostic victim live exceeds erased");
    }
    const uint32_t bucket = age_bucket(seal_age_pages, AGE_BUCKETS);
    View* views[2] = {&full_, measuring_ ? &measurement_ : NULL};
    for (uint32_t index = 0; index < 2; ++index) {
        if (views[index] == NULL) {
            continue;
        }
        GroupStats& stats = views[index]->groups[group];
        ++stats.victims;
        stats.copied_pages += live_pages;
        stats.erased_pages += erased_pages;
        ++stats.seal_age_log2_hist[bucket];
    }
}



void AdaptiveMechanismDiagnostics::record_final_occupancy(
    const std::vector<uint64_t>& sealed_units,
    const std::vector<uint64_t>& quotas) {
    final_sealed_units_ = sealed_units;
    final_quotas_ = quotas;
}

void AdaptiveMechanismDiagnostics::begin_measurement() {
    measuring_ = true;
}

void AdaptiveMechanismDiagnostics::write_view(
    std::ostream& output,
    const View& view) const {
    output << "{\"groups\":[";
    for (uint32_t group = 0; group < maximum_groups_; ++group) {
        const GroupStats& stats = view.groups[group];
        if (group) {
            output << ',';
        }
        output << "{\"group\":" << group
               << ",\"host_pages\":" << stats.host_pages
               << ",\"migration_pages\":" << stats.migration_pages
               << ",\"gc_in_pages\":" << stats.gc_in_pages
               << ",\"gc_out_pages\":" << stats.gc_out_pages
               << ",\"victims\":" << stats.victims
               << ",\"copied_pages\":" << stats.copied_pages
               << ",\"erased_pages\":" << stats.erased_pages
               << ",\"seal_age_log2_hist\":";
        write_u64_vector(output, stats.seal_age_log2_hist);
        output << ",\"relocation_count_hist\":";
        write_u64_vector(output, stats.relocation_count_hist);
        output << '}';
    }
    output << "],\"relocation_flow\":[";
    for (uint32_t source = 0; source < maximum_groups_; ++source) {
        if (source) {
            output << ',';
        }
        output << '[';
        for (uint32_t target = 0; target < maximum_groups_; ++target) {
            if (target) {
                output << ',';
            }
            output << view.flow[
                static_cast<size_t>(source) * maximum_groups_ + target];
        }
        output << ']';
    }
    output << "]}";
}

void AdaptiveMechanismDiagnostics::write_result(
    uint64_t host_write_pages,
    uint64_t gc_write_pages,
    const std::string& policy_state) const {
    uint64_t classified_host = 0;
    uint64_t classified_gc = 0;
    for (uint32_t group = 0; group < maximum_groups_; ++group) {
        classified_host += full_.groups[group].host_pages;
        classified_gc += full_.groups[group].gc_in_pages;
    }
    // Every host page and every GC copy must be attributed to exactly one
    // group, otherwise the per-group decomposition cannot be read as a split
    // of the replay's own counters.
    if (classified_host != host_write_pages || classified_gc != gc_write_pages) {
        throw std::logic_error(
            "adaptive diagnostic group totals do not equal simulator counters");
    }
    std::ofstream output(output_path_.c_str(), std::ios::trunc);
    if (!output) {
        throw std::runtime_error(
            "cannot write adaptive mechanism diagnostics: " + output_path_);
    }
    output << std::setprecision(17)
           << "{\"schema\":\"weave-minos-mechanism-v1\""
           << ",\"policy\":\"" << policy_name_ << "\""
           << ",\"maximum_groups\":" << maximum_groups_
           << ",\"relocation_count_buckets\":" << GC_COUNT_BUCKETS
           << ",\"simulator_host_write_pages\":" << host_write_pages
           << ",\"simulator_gc_write_pages\":" << gc_write_pages
           << ",\"classified_host_write_pages\":" << classified_host
           << ",\"classified_gc_write_pages\":" << classified_gc
           << ",\"measurement_started\":" << (measuring_ ? "true" : "false")
           << ",\"policy_state\":\"" << policy_state << "\""
           << ",\"final_sealed_units\":";
    write_u64_vector(output, final_sealed_units_);
    output << ",\"final_quotas\":";
    write_u64_vector(output, final_quotas_);
    output << ",\"full_window\":";
    write_view(output, full_);
    output << ",\"measurement_window\":";
    write_view(output, measurement_);
    output << "}\n";
    if (!output) {
        throw std::runtime_error(
            "failed to write adaptive mechanism diagnostics: " + output_path_);
    }
}

}  // namespace wasp

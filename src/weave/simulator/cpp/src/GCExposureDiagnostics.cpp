#include "GCExposureDiagnostics.hpp"

#include <fstream>
#include <limits>
#include <stdexcept>

namespace wasp {
namespace {
const uint64_t UNKNOWN_CLOCK = std::numeric_limits<uint64_t>::max();
const unsigned UNKNOWN_BIN = std::numeric_limits<unsigned>::max();
uint32_t source_id(uint64_t vba) { return static_cast<uint32_t>(vba >> 40); }
uint64_t age(uint64_t now, uint64_t then) {
    if (then == UNKNOWN_CLOCK || then > now) {
        throw std::logic_error("GC exposure clock is absent or reversed");
    }
    return now - then;
}
}  // namespace

GCExposureDiagnostics::GCExposureDiagnostics(
    const std::string& output, uint32_t segments)
    : output_(output), phase_(0), first_append_(segments, UNKNOWN_CLOCK) {
    std::ifstream existing(output.c_str());
    if (existing.good()) {
        throw std::runtime_error("GC exposure output already exists: " + output);
    }
}

void GCExposureDiagnostics::begin_measurement() { phase_ = 1; }

void GCExposureDiagnostics::record_prefill(uint64_t vba, uint64_t clock) {
    const Version version = {false, UNKNOWN_CLOCK, clock, 0};
    if (!versions_.emplace(vba, version).second) {
        throw std::logic_error("duplicate GC exposure prefill VBA");
    }
    ++sources_[source_id(vba)].prefill;
}

void GCExposureDiagnostics::record_host_write(uint64_t vba, uint64_t clock) {
    const Version version = {true, clock, clock, 0};
    versions_[vba] = version;
    ++sources_[source_id(vba)].phases[phase_].host;
}

void GCExposureDiagnostics::record_delete(uint64_t vba) {
    if (versions_.erase(vba) != 1) {
        throw std::logic_error("GC exposure deletion has no live version");
    }
    ++sources_[source_id(vba)].deleted;
}

void GCExposureDiagnostics::record_append(uint32_t segment, uint64_t clock) {
    if (first_append_.at(segment) == UNKNOWN_CLOCK) {
        first_append_[segment] = clock;
    }
}

unsigned GCExposureDiagnostics::age_bin(uint64_t value) {
    unsigned bin = 0;
    while (value) { ++bin; value >>= 1; }
    return bin;
}

void GCExposureDiagnostics::record_copy(uint64_t vba, uint64_t clock) {
    const auto found = versions_.find(vba);
    if (found == versions_.end()) {
        throw std::logic_error("GC exposure copy has no live version");
    }
    Version& version = found->second;
    const unsigned kind = (version.known_birth ? 0 : 2) +
                          (version.copies == 0 ? 0 : 1);
    Counts& counts = sources_[source_id(vba)].phases[phase_];
    ++counts.copies[kind];
    const unsigned logical = version.known_birth
        ? age_bin(age(clock, version.birth)) : UNKNOWN_BIN;
    ++counts.ages[AgeKey(kind, logical, age_bin(age(clock, version.physical)))];
    ++version.copies;
    version.physical = clock;
}

void GCExposureDiagnostics::record_victim(
    uint32_t segment, uint32_t native_class, uint32_t used, uint32_t valid,
    uint64_t seal_clock, uint64_t clock) {
    if (valid > used) throw std::logic_error("GC exposure victim live exceeds used");
    const uint64_t seal_age = age(clock, seal_clock);
    const uint64_t first_age = age(clock, first_append_.at(segment));
    Victims& entry = victims_[VictimKey(
        phase_, native_class, valid, age_bin(seal_age), age_bin(first_age))];
    ++entry.count;
    entry.copied += valid;
    entry.net_freed += used - valid;
    entry.erased += used;
    entry.seal_age_sum += seal_age;
    entry.first_append_age_sum += first_age;
}

void GCExposureDiagnostics::release_segment(uint32_t segment) {
    first_append_.at(segment) = UNKNOWN_CLOCK;
}

uint64_t GCExposureDiagnostics::copy_total(const Counts& counts) {
    uint64_t total = 0;
    for (unsigned index = 0; index != 4; ++index) total += counts.copies[index];
    return total;
}

void GCExposureDiagnostics::write_counts(std::ostream& out, const Counts& c) {
    out << "{\"host_pages\":" << c.host
        << ",\"gc_pages\":" << copy_total(c)
        << ",\"known_first_gc_pages\":" << c.copies[0]
        << ",\"known_repeat_gc_pages\":" << c.copies[1]
        << ",\"unknown_birth_gc_pages\":" << c.copies[2] + c.copies[3]
        << ",\"unknown_birth_first_gc_pages\":" << c.copies[2]
        << ",\"unknown_birth_repeat_gc_pages\":" << c.copies[3]
        << ",\"age_joint\":[";
    bool comma = false;
    for (const auto& entry : c.ages) {
        if (comma) out << ',';
        comma = true;
        out << "{\"copy_kind\":" << std::get<0>(entry.first)
            << ",\"logical_age_bin\":";
        if (std::get<1>(entry.first) == UNKNOWN_BIN) out << "null";
        else out << std::get<1>(entry.first);
        out << ",\"physical_age_bin\":" << std::get<2>(entry.first)
            << ",\"pages\":" << entry.second << '}';
    }
    out << "]}";
}

void GCExposureDiagnostics::write_result(
    uint64_t native_host, uint64_t native_gc,
    uint64_t native_victims, uint64_t native_live) const {
    uint64_t host = 0, gc = 0, victim_count = 0, victim_gc = 0;
    uint64_t phase_host[2] = {}, phase_gc[2] = {};
    for (const auto& source : sources_) {
        for (unsigned phase = 0; phase != 2; ++phase) {
            const Counts& counts = source.second.phases[phase];
            phase_host[phase] += counts.host;
            phase_gc[phase] += copy_total(counts);
            uint64_t histogram_pages = 0;
            for (const auto& entry : counts.ages) histogram_pages += entry.second;
            if (histogram_pages != copy_total(counts)) {
                throw std::logic_error("GC exposure age histogram mismatch");
            }
        }
    }
    host = phase_host[0] + phase_host[1];
    gc = phase_gc[0] + phase_gc[1];
    for (const auto& entry : victims_) {
        victim_count += entry.second.count;
        victim_gc += entry.second.copied;
    }
    if (host != native_host || gc != native_gc || victim_gc != gc ||
        victim_count != native_victims || versions_.size() != native_live) {
        throw std::logic_error("GC exposure native H/G/victim/live conservation failed");
    }
    std::ofstream out(output_.c_str());
    if (!out) throw std::runtime_error("cannot write GC exposure output: " + output_);
    out << "{\"schema\":\"wasp-gc-exposure-v1\","
        "\"source_encoding\":\"vba_high_24_bits\","
        "\"clock\":\"native_logical_timestamp_including_prefill_M_rejected\","
        "\"age_bin\":\"0=zero; b>=1:[2^(b-1),2^b)\","
        "\"copy_kinds\":[\"known_first\",\"known_repeat\","
        "\"unknown_birth_first\",\"unknown_birth_repeat\"],"
        "\"host_pages\":" << host << ",\"gc_pages\":" << gc
        << ",\"live_pages\":" << native_live
        << ",\"gc_victims\":" << victim_count
        << ",\"warmup_host_pages\":" << phase_host[0]
        << ",\"measurement_host_pages\":" << phase_host[1]
        << ",\"warmup_gc_pages\":" << phase_gc[0]
        << ",\"measurement_gc_pages\":" << phase_gc[1]
        << ",\"sources\":[";
    bool comma = false;
    for (const auto& source : sources_) {
        if (comma) out << ',';
        comma = true;
        out << "{\"source_id\":" << source.first
            << ",\"prefill_pages\":" << source.second.prefill
            << ",\"deleted_pages\":" << source.second.deleted
            << ",\"host_pages\":" << source.second.phases[0].host + source.second.phases[1].host
            << ",\"gc_pages\":" << copy_total(source.second.phases[0]) + copy_total(source.second.phases[1])
            << ",\"warmup\":";
        write_counts(out, source.second.phases[0]);
        out << ",\"measurement\":";
        write_counts(out, source.second.phases[1]);
        out << '}';
    }
    out << "],\"victim_histogram\":[";
    comma = false;
    for (const auto& entry : victims_) {
        if (comma) out << ',';
        comma = true;
        const VictimKey& key = entry.first;
        const Victims& value = entry.second;
        out << "{\"measurement\":" << (std::get<0>(key) ? "true" : "false")
            << ",\"native_class\":" << std::get<1>(key)
            << ",\"valid_pages\":" << std::get<2>(key)
            << ",\"seal_age_bin\":" << std::get<3>(key)
            << ",\"first_append_age_bin\":" << std::get<4>(key)
            << ",\"victims\":" << value.count
            << ",\"copied_pages\":" << value.copied
            << ",\"net_freed_pages\":" << value.net_freed
            << ",\"erased_pages\":" << value.erased
            << ",\"seal_age_sum\":" << value.seal_age_sum
            << ",\"first_append_age_sum\":" << value.first_append_age_sum << '}';
    }
    out << "]}\n";
    if (!out) throw std::runtime_error("failed writing GC exposure output: " + output_);
}

}  // namespace wasp

#pragma once

#include <cstdint>
#include <iosfwd>
#include <map>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace wasp {

// Read-only shadow accounting. No field is consulted by the FTL or policies.
class GCExposureDiagnostics {
public:
    GCExposureDiagnostics(const std::string& output, uint32_t segments);
    void begin_measurement();
    void record_prefill(uint64_t vba, uint64_t clock);
    void record_host_write(uint64_t vba, uint64_t clock);
    void record_delete(uint64_t vba);
    void record_append(uint32_t segment, uint64_t clock);
    void record_copy(uint64_t vba, uint64_t clock);
    void record_victim(uint32_t segment, uint32_t native_class,
                       uint32_t used, uint32_t valid,
                       uint64_t seal_clock, uint64_t clock);
    void release_segment(uint32_t segment);
    void write_result(uint64_t native_host, uint64_t native_gc,
                      uint64_t native_victims, uint64_t native_live) const;

private:
    struct Version {
        bool known_birth;
        uint64_t birth, physical, copies;
    };
    // kind: known first/repeat, unknown-birth first/repeat.
    typedef std::tuple<unsigned, unsigned, unsigned> AgeKey;
    struct Counts {
        uint64_t host = 0;
        uint64_t copies[4] = {};
        std::map<AgeKey, uint64_t> ages;
    };
    struct Source {
        uint64_t prefill = 0, deleted = 0;
        Counts phases[2];
    };
    // phase, native class, valid pages, seal age bin, first-append age bin.
    typedef std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned> VictimKey;
    struct Victims {
        uint64_t count = 0, copied = 0, net_freed = 0, erased = 0;
        uint64_t seal_age_sum = 0, first_append_age_sum = 0;
    };
    static unsigned age_bin(uint64_t age);
    static uint64_t copy_total(const Counts& counts);
    static void write_counts(std::ostream& out, const Counts& counts);
    std::string output_;
    unsigned phase_;
    std::unordered_map<uint64_t, Version> versions_;
    std::map<uint32_t, Source> sources_;
    std::vector<uint64_t> first_append_;
    std::map<VictimKey, Victims> victims_;
};

}  // namespace wasp

#pragma once
#include "RUDiagnosticInput.hpp"
#include <unordered_map>
#include <vector>

namespace wasp {
// Optional read-only observer. Future labels never reach FTL/policy state.
class RULifecycleDiagnostics {
public:
    RULifecycleDiagnostics(const std::string& clock, const std::string& samples,
                           const std::string& prefix, uint32_t units);
    void event(unsigned kind, uint64_t volume, uint64_t lba, uint64_t length);
    void begin_measurement() { measurement_ = true; }
    void append(uint32_t unit, uint32_t cls, uint64_t vba, bool prefill,
                bool host, uint64_t logical, uint64_t host_clock);
    void seal(uint32_t unit, uint32_t cls, uint32_t used, uint32_t live,
              uint64_t logical, uint64_t host, double theta);
    void snapshot(const char* event, uint32_t unit, uint32_t cls, uint32_t used,
                  uint32_t live, uint64_t logical, uint64_t host, double theta);
    void release(uint32_t unit);
    void finish(uint64_t host, uint64_t gc, uint64_t victims, uint64_t logical);
private:
    struct Version { ru::Sample label; uint64_t copies; };
    struct Append { ru::Sample label; uint64_t wall, logical, host, copies; };
    struct Unit {
        uint64_t generation=0, first_wall=ru::UNKNOWN, first_logical=ru::UNKNOWN,
                 first_host=ru::UNKNOWN, seal_wall=ru::UNKNOWN,
                 seal_logical=ru::UNKNOWN, seal_host=ru::UNKNOWN;
        bool active=false, sealed=false;
        std::vector<Append> samples;
    };
    bool next_birth(ru::Sample& sample);
    void flush_samples(uint32_t unit, const char* state);
    void check_outputs();
    std::string prefix_;
    std::ifstream clocks_, births_;
    std::ofstream lifecycle_, samples_;
    ru::Header header_;
    std::unordered_map<uint64_t, Version> versions_;
    std::vector<Unit> units_;
    uint64_t wall_=ru::UNKNOWN, previous_wall_=0, clock_pages_=0,
             prefill_seen_=0, prefill_expected_=0, observed_host_=0,
             observed_gc_=0, victims_=0, seals_=0, sample_appends_=0,
             native_offset_=ru::UNKNOWN;
    bool measurement_=false;
};
}

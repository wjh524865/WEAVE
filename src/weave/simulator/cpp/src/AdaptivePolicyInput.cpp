#include "AdaptivePolicyInput.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>

namespace wasp {
namespace {

const char* const MINOS_SCHEMA = "wasp-minos-policy-v1";
const char* const MINOS_SOURCE_SHA256 =
    "3358ba57611a4518b74eeb7de51b7cc5f71a498dbb23cabfe8199c7e2ea13cdf";

uint64_t parse_u64(const std::string& key, const std::string& value) {
    if (value.empty() || value[0] == '-') {
        throw std::runtime_error("invalid adaptive-policy integer for " + key);
    }
    size_t parsed = 0;
    uint64_t result = 0;
    try {
        result = std::stoull(value, &parsed);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid adaptive-policy integer for " + key);
    }
    if (parsed != value.size()) {
        throw std::runtime_error("invalid adaptive-policy integer for " + key);
    }
    return result;
}

uint32_t parse_u32(const std::string& key, const std::string& value) {
    const uint64_t result = parse_u64(key, value);
    if (result > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("adaptive-policy integer exceeds uint32 for " + key);
    }
    return static_cast<uint32_t>(result);
}

}  // namespace

MinosPolicyInput read_minos_policy_input(const std::string& path) {
    std::ifstream input(path.c_str());
    if (!input) {
        throw std::runtime_error("cannot open MINOS policy config: " + path);
    }
    std::string schema;
    if (!std::getline(input, schema) || schema != MINOS_SCHEMA) {
        throw std::runtime_error("MINOS policy config schema mismatch");
    }
    MinosPolicyInput result;
    std::set<std::string> seen;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }
        std::istringstream fields(line);
        std::string key;
        std::string value;
        std::string extra;
        if (!(fields >> key >> value) || fields >> extra || !seen.insert(key).second) {
            throw std::runtime_error("invalid or duplicate MINOS policy config line");
        }
        if (key == "source_sha256") {
            result.source_sha256 = value;
        } else if (key == "user_virtual_streams") {
            result.policy.user_virtual_streams = parse_u32(key, value);
        } else if (key == "gc_virtual_streams") {
            result.policy.gc_virtual_streams = parse_u32(key, value);
        } else if (key == "physical_streams") {
            result.policy.physical_streams = parse_u32(key, value);
        } else if (key == "recluster_segment_writes") {
            result.policy.recluster_segment_writes = parse_u32(key, value);
        } else if (key == "victim_policy") {
            if (value != "cost_benefit") {
                throw std::runtime_error("MINOS victim_policy must be cost_benefit");
            }
        } else {
            throw std::runtime_error("unknown MINOS policy config field: " + key);
        }
    }
    const char* required[] = {
        "source_sha256", "user_virtual_streams", "gc_virtual_streams",
        "physical_streams", "recluster_segment_writes", "victim_policy",
    };
    for (size_t index = 0; index < sizeof(required) / sizeof(required[0]); ++index) {
        if (seen.find(required[index]) == seen.end()) {
            throw std::runtime_error(
                "missing MINOS policy config field: " + std::string(required[index]));
        }
    }
    if (result.source_sha256 != MINOS_SOURCE_SHA256) {
        throw std::runtime_error("MINOS source_sha256 does not match the supplied paper");
    }
    if (result.policy.user_virtual_streams !=
            ssd_policy::minos::MINOS_USER_VIRTUAL_STREAMS || result.policy.gc_virtual_streams !=
            ssd_policy::minos::MINOS_GC_VIRTUAL_STREAMS || result.policy.physical_streams !=
            ssd_policy::minos::MINOS_PHYSICAL_STREAMS || result.policy.recluster_segment_writes == 0) {
        throw std::runtime_error("MINOS policy config differs from the paper defaults");
    }
    return result;
}

}  // namespace wasp
